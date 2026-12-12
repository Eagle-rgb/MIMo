""" Training script for the demonstration experiments.

This script allows simple training and testing of RL algorithms in the demo environments with a command line
interface. A selection of RL algorithms from the Stable Baselines3 library can be selected.
Interactive rendering is disabled during training to speed up computation, but enabled during testing, so the behaviour
of the model can be observed directly.

Trained models are saved into the "models/<scenario>" directory, i.e. if you train a reach model and name it
"my_model", it will be saved under "models/reach/my_model".

To train a given algorithm for some number of time steps::

    python illustrations.py --env=reach --train_for=200000 --test_for=1000 --algorithm=PPO --save_model=<model_suffix>

To review a trained model::

    python illustrations.py --env=reach --test_for=1000 --load_model=<your_model_suffix>

The available algorithms are ``PPO, SAC, TD3, DDPG, A2C``.
"""

import csv
import os
import gymnasium as gym
import time
import argparse
import cv2

import mimoEnv
from mimoEnv.envs.mimo_env import MIMoEnv
from mimoEnv.envs.mimo_env import DEFAULT_PROPRIOCEPTION_PARAMS, PROPRIOCEPTION_PARAMS_ONLY_QPOS, DEFAULT_VISION_PARAMS
from mimoActuation.actuation import SpringDamperModel
from mimoActuation.muscle import MuscleModel
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY

from render.utils import (evaluation_img, evaluation_video, create_renderer,
                          create_top_down_camera, render_top_down, DEFAULT_RENDER_FPS,
                          create_video_camera, create_video_renderer, render_video_frame)

from mimoEnv.envs.roll_over_wrapper import MIMoRollOverWrapper
from stable_baselines3.common.vec_env import DummyVecEnv

from datetime import datetime
import yaml

import numpy as np
import torch

from mimoEnv.envs.roll_over import TOUCH_PARAMS as ROLL_OVER_TOUCH_PARAMS
from mimoEnv.envs.roll_over import (LIMBS, LIMB_GROUPS, MISSING_LIMB_MODES,
                                    parse_missing_limb)
from mimoEnv.envs.roll_over_callback import RollOverCallback, RollOverEvalCallback
from mimoEnv.envs.morphological_curriculum import make_curriculum_callback
from mimoEnv.envs.isr_callback import ISRCallback
from stable_baselines3.common.callbacks import CallbackList

from mimoEnv.utils import load_model_yaml

from PIL import Image
import mujoco

# Algorithms that keep a replay buffer, and therefore accept --buffer_size / --train_freq and
# can carry a HerReplayBuffer. PPO and A2C are on-policy and take none.
OFF_POLICY_ALGORITHMS = ('SAC', 'TD3', 'DDPG')

# Episode horizon of MIMoRollOver-v0, from the TimeLimit set in mimoEnv/__init__.py.
ROLL_OVER_EPISODE_STEPS = 500

from mimoEnv.envs.gaussiannoiseobswrapper import GaussianNoiseObsWrapper


def weights_fingerprint(policy):
    """Short sha1 over every parameter and buffer of ``policy``, in state_dict order.

    Printed by '--net_seed' so that two runs can be confirmed to have started from the same
    weights from their logs alone.
    """
    import hashlib
    digest = hashlib.sha1()
    for name, tensor in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:12]


def test(wrapped_env, save_dir, model=None, render_video=False, render_frames=False,
         render_actuations=False, roll_over_starting_position='prone', log_obs=None,
         render_video_filename="episode_0", render_fps=DEFAULT_RENDER_FPS, seed=None):
    """ Tests the model for one episode.

    Args:
        wrapped_env (MIMoEnv): The wrapped (!) environment on which the model should be tested. This does not have to be the same training
            environment, but action and observation spaces must match.
        save_dir (str): The directory in which any rendered videos will be saved.
        model:  The stable baselines model object. If ``None`` we take random actions instead. Default ``None``.
        render_video (bool): If ``True``, all episodes during testing will be recorded and saved as videos in
            `save_dir`.
        render_frames (bool): If ``True``, records in total 4 frames during the rollover - including the final image.
        render_actuations (bool): If ``True``, renders on the top right corner a plot of the muscle actuations.
        log_obs (bool | None): If ``True``, writes 'episode_<n>_obs.csv' next to the video: one row
            per step with every 'robot:*' joint angle in degrees, the vestibular sensors, and the
            derived rotation measures. ``None`` (the default) means "follow 'render_video'", so a
            rendered video always comes with the numbers behind it -- reading a posture off a video
            is guesswork otherwise.
        render_fps (float): Frames per second written into the video. One env step is 10 ms, so
            100 is real time and the default 60 plays the roll at 0.6x. Does not resample: every
            step is one frame either way, only the playback rate changes.
        seed (int | None): Seed of the start states ('--init_seed'). ``None`` is unseeded.
    """ 
    obs, _ = wrapped_env.reset(seed=seed)
    images = []
    done=False
    trunc=False
    im_counter = 0
    # Disable isr for testing.
    # 08.08.2026 Guarded against 'model is None'. main() explicitly allows a
    # None model ("we just take random actions"), but this loop dereferenced it
    # unconditionally, so that path raised AttributeError and had in fact never
    # run. Without a model there is no VecEnv, so reach the env directly.
    if model is not None:
        for env in model.get_env().envs:
            env.unwrapped.isr=False
    else:
        wrapped_env.unwrapped.isr=False


    print("Testing model...")

    # 20.08.2026 Per-step observation log written alongside the video. Replaces the commented-out
    # 'proprio_observations' blocks that used to sit here and only ever produced summary .npz
    # files; what is actually needed when watching a rollout is "what was this joint doing at that
    # frame", which needs the per-step values under their joint names.
    if log_obs is None:
        log_obs = render_video
    obs_rows = []
    unw = wrapped_env.unwrapped
    joint_names = [unw.model.joint(i).name for i in range(unw.model.njnt)
                   if unw.model.joint(i).name.startswith('robot:')]
    joint_adr = [unw.model.jnt_qposadr[unw.model.joint(n).id] for n in joint_names]
    joint_labels = [n.replace('robot:', '') for n in joint_names]
    is_roll_over = hasattr(unw, 'get_achieved_goal_cos')

    def observation_row(step, action):
        row = {'step': step}
        row.update({f'{lbl}_deg': float(np.degrees(unw.data.qpos[adr]))
                    for lbl, adr in zip(joint_labels, joint_adr)})
        vest = unw.get_vestibular_obs()
        for i, k in enumerate(('acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z')):
            row[f'vestibular_{k}'] = float(vest[i])
        if is_roll_over:
            row['rho'] = float(unw.get_achieved_goal_cos_mean()[0])
            row['hip_deg'] = float(unw.get_achieved_rotation_degrees('hip'))
            row['chest_deg'] = float(unw.get_achieved_rotation_degrees('chest'))
            row['dot_hip'] = float(unw.get_dot_local_x_to_global_z('hip'))
            row['dot_chest'] = float(unw.get_dot_local_x_to_global_z('chest'))
            # Gravity direction expressed in the HIP frame. The head->hip rotation depends only on
            # the joints between them, so the root free joint cancels and this stays something
            # MIMo could in principle sense. At rest its x component equals 'dot_hip'; while he is
            # moving it does not, because an accelerometer reports gravity PLUS self-acceleration.
            site = unw.model.site('vestibular').id
            R_site = unw.data.site_xmat[site].reshape(3, 3)
            R_hip = unw.data.xmat[unw.model.body('hip').id].reshape(3, 3)
            acc_hip = (R_hip.T @ R_site) @ vest[:3]
            for i, k in enumerate('xyz'):
                row[f'hipframe_acc_{k}'] = float(acc_hip[i])
        row['action_sq_sum'] = float(np.square(action).sum()) if action is not None else 0.0
        return row

    def write_obs_csv(counter):
        if not (log_obs and obs_rows):
            return
        path = os.path.join(save_dir, f'{render_video_filename}_obs.csv')
        with open(path, 'w', newline='') as fh:
            writer = csv.DictWriter(fh, fieldnames=list(obs_rows[0].keys()))
            writer.writeheader()
            writer.writerows(obs_rows)
        print(f"Wrote {len(obs_rows)} observation rows to '{path}'")
        last = obs_rows[-1]
        print("Final head and hip joint angles (degrees):")
        for lbl in ('head_swivel', 'head_tilt_side', 'head_tilt',
                    'hip_lean1', 'hip_rot1', 'hip_bend1'):
            key = f'{lbl}_deg'
            if key in last:
                jid = unw.model.joint(f'robot:{lbl}').id
                rng = np.degrees(unw.model.jnt_range[jid])
                print(f"    {lbl:<16} {last[key]:+8.2f}   (range {rng[0]:+.0f} .. {rng[1]:+.0f})")

    n_steps = 0
    reached_45_deg=False
    reached_side_lying=False

    renderer = create_renderer(wrapped_env.unwrapped.model)
    cam = create_top_down_camera(roll_over_starting_position)

    # 20.10.2026 The video has its own renderer and camera. It used to be
    # 'wrapped_env.unwrapped.mujoco_renderer.render(...)', i.e. gymnasium's default free camera,
    # which frames the scene too tightly for MIMo -- head and feet were cut off in every frame.
    # The camera is built here, after the reset, because it aims itself at MIMo once and then
    # stays where it is for the whole episode. See 'create_video_camera'.
    video_renderer = None
    video_cam = None
    if render_video and not render_actuations:
        video_renderer = create_video_renderer(wrapped_env.unwrapped.model, size=480)
        video_cam = create_video_camera(wrapped_env.unwrapped.model, wrapped_env.unwrapped.data)

    def get_frame():
        if render_actuations:
            return evaluation_img(wrapped_env, up='actuations')
        else:
            # 08.08.2026 '.unwrapped': gym.make returns a TimeLimit wrapper, so neither the
            # model nor the data is reachable on the top-level object.
            return render_video_frame(wrapped_env.unwrapped.data, video_renderer, video_cam)
        
    def save_image(name):
        save_name=os.path.join(save_dir, f'{name}.pdf')
        frame = render_top_down(wrapped_env.unwrapped.data, renderer, cam)
        Image.fromarray(frame).save(save_name)
        
    # Render initial frame.
    if render_frames:
        save_image('frame_1')

    if log_obs:
        obs_rows.append(observation_row(0, None))

    while not done and not trunc:
        if model is None:
            action = wrapped_env.action_space.sample()
        else:
            # 08.08.2026 Was 'determinstic=True' (typo). SB3 2.5.0 rejects the
            # unknown kwarg with TypeError, so --test crashed for every loaded
            # model, not just here. Commit e599f62 ("Changed policy execution
            # to 'deterministic' when not training") shows the intent.
            action, _ = model.predict(obs, deterministic=True)

        obs, _, done, trunc, info = wrapped_env.step(action)
        n_steps += 1

        if log_obs:
            obs_rows.append(observation_row(n_steps, action))
        if render_video:
            images.append(get_frame())

        curr_45_deg_reached = info['45_deg'] == 1.0
        curr_side_lying_reached = info['side_lying'] == 1.0

        if not reached_45_deg and curr_45_deg_reached:
            reached_45_deg = True
            print("Reached 45 deg! Saving image...")

            if render_frames:
                save_image('frame_2')

        if not reached_side_lying and curr_side_lying_reached:
            reached_side_lying = True
            print("Reached side lying! Saving image...")

            if render_frames:
                save_image('frame_3')

        if done or trunc:
            time.sleep(1)

            print(f"Roll Over took {n_steps} steps.")

            if render_frames:
                save_image('frame_4')

            write_obs_csv(im_counter)
            obs_rows = []

            obs, _ = wrapped_env.reset()
            if render_video:
                save_name=os.path.join(save_dir, render_video_filename + ".mp4")
                print("Rendering video as '"+save_name+"'")
                render_height = 720 if render_actuations else 480
                render_width = 480
                evaluation_video(images, save_name=save_name, frame_rate=render_fps,
                                 resolution=((render_width, render_height)))

                images = []
                im_counter += 1

    if video_renderer is not None:
        video_renderer.close()

    wrapped_env.reset()

def train(model, train_for, save_every, save_dir, isr, argparse_args, save_intermediate=False,
          eval_callback=None):
    """ Training function of a model.

    If 'isr' is active, then trains the model for 75% with 'isr' enabled and the remaining last 25%
    with it disabled to make a training that is comparable to method that have 'isr' disabled
    throughout.

    Args:
        model: The stable baselines model object. Must not be ``None``.
        train_for (int): The number of timesteps to train. This will be broken into multiple episodes.
        save_every (int): Number of timesteps where we save a model.
        save_dir (str): The path to save the model.
        isr (bool): Activate Initial State Randomization?
        save_intermediate (bool): Save intermediate model at reaching 50% side lying success rate?
        eval_callback: Optional RollOverEvalCallback. Runs the reported evaluation protocol
            periodically and keeps the best model, since a run's final policy is not reliably
            its best one.
    """ 
    counter = 0
    train_for_total = train_for
    callback_logger = RollOverCallback(save_intermediate=save_intermediate, save_dir=save_dir)
    # 11.09.2026 'save_dir' so the curriculum can keep its own record ('mgc.yml') of the ladder it
    # drew and of every swap that fired -- see morphological_curriculum.RECORD_FILE.
    callback_morph = make_curriculum_callback(argparse_args, save_dir=save_dir)

    callbacks = [callback_logger]

    if isr:
        callbacks.append(ISRCallback(train_for_total))

    if callback_morph:
        callbacks.append(callback_morph)

    if eval_callback is not None:
        callbacks.append(eval_callback)

    while train_for > 0:
        counter += 1
        
        # How many steps we should take in this training iteration
        train_for_iter = min(train_for, save_every)

        # How many training steps will remain after this training iteration.
        train_for = train_for - train_for_iter

        model.learn(total_timesteps=train_for_iter,
                    reset_num_timesteps=False,
                    callback=callbacks)

        model.save(os.path.join(save_dir, "model_" + str(counter)))


def load_observation_normalization_dict(obs):
    """ Loads the dictionary containing values for obseration normalization.
    Returns 'None' on error. Requires 'obs' as parameter to check for matching
    dimensions. If dimensions missmatch, returns 'None' aswell.
    Else returns tuple mean_dict and std_dict.
    """
    # The location of the normalization data. The files are created on
    # 01.02.2026.
    path = os.path.join('.', 'mimoEnv', 'envs', 'normalization')
    mean_dict = {}
    std_dict = {}

    for key in ["observation", "touch", "vestibular"]:
        if key not in obs:
            continue

        try:
            data = np.load(os.path.join(path, f"obs_stats_{key}.npz"))
        except:
            print(f"Could not load normalization files. Could not find "\
                  f"normalization file for key {key}.")
            return None, None
        
        try:
            mean_dict[key] = data['mean']
            std_dict[key] = data['std']

            # Fix very small values for std to prevent divide by zeros.
            std_dict[key][abs(std_dict[key]) < 1e-6] = 1.0

            # Check dimensions.
            dim_mean = mean_dict[key].shape[0]
            dim_std = std_dict[key].shape[0]

            obs_shape = obs[key].shape[0]

            if obs_shape != dim_mean:
                print(f"Dimension mismatch of mean statistic for observation {key}. "\
                      f"Expected shape: {obs_shape}, Actual shape: {dim_mean}.")
                return None, None
            
            if obs_shape != dim_std:
                print(f"Dimension mismatch of std statistic for observation {key}. "\
                      f"Expected shape: {obs_shape}, Actual shape: {dim_std}.")
                return None, None
        except:
            print(f"Observation normalization: Something went wrong...")
            return None, None

    print("Successfully loaded observation normalization.")
    return mean_dict, std_dict



def parse_proprio(proprio_args_string: str):
    """ Parses proprio arguments. Returns None if invalid. Expects
    proprio arguments of the format <arg>|<arg>|...
    'arg' may only be 'position','velocity','torque','limits' and 'actuation'
    and may not contain duplicates! Returns a list of proprioception parameters. """
    separated = proprio_args_string.split('|')

    # Check if each argument is valid.
    # Check for duplicates.
    for i in range(len(separated)):
        item = separated[i]
        if (item in separated[i+1:]):
            raise ValueError("Proprio Argument " + item + " duplicate! Do not specify duplicates!")

    # Check that each entry is a valid proprioception argument.
    for item in separated:
        if item not in ["position", "velocity", "torque", "limits", "actuation"]:
            raise ValueError("Proprio List contains invalid argument " + item)

    return separated


def missing_limb_arg(value):
    """ argparse wrapper around 'parse_missing_limb'.

    argparse discards a ValueError's message and prints only "invalid value", which would hide
    the list of allowed limbs -- exactly the thing someone who mistyped one needs to see.
    """
    try:
        return parse_missing_limb(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def parse_net_arch(value):
    """ '--net_arch' -> the 'net_arch' entry of SB3's 'policy_kwargs', or None for SB3's default.

    13.09.2026 Written for the PPO sweep over the muscle model. Takes a comma-separated list of
    hidden layer widths and gives actor and critic the same shape, which is the only form a sweep
    over "how big is the network" needs: '--net_arch=256,256' becomes
    'dict(pi=[256, 256], vf=[256, 256])'. SB3's own default for 'MultiInputPolicy' is
    'dict(pi=[64, 64], vf=[64, 64])', so '--net_arch=64,64' reproduces every stored run exactly.

    Separate actor and critic shapes are deliberately NOT spelled here -- edit 'policy_kwargs' at
    the call site for that. A CLI syntax for it would be one more thing to round-trip through
    'data.yml' for a case nobody has needed yet.
    """
    if value is None:
        return None
    try:
        layers = [int(width) for width in str(value).replace(' ', '').split(',') if width != '']
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"--net_arch expects a comma-separated list of integers, e.g. '256,256'; got "
            f"'{value}'.") from error
    if not layers or any(width < 1 for width in layers):
        raise argparse.ArgumentTypeError(
            f"--net_arch needs at least one layer and every width must be >= 1; got '{value}'.")
    return dict(pi=list(layers), vf=list(layers))


def main():
    """ CLI for the demonstration environments.

    Command line interface that can train and load models for the standup scenario. Possible parameters are:

    - ``--env``: The demonstration environment to use. Must be one of ``reach, standup, selfbody, catch, roll_over``.
    - ``--train_for``: The number of time steps to train. No training takes place if this is 0. Default 0.
    - ``--test``: Whether to test the trained model. If set, tests the trained model for one episode. Use
      flag '--render_video' to render the testing.
    - ``--save_every``: The number of time steps between model saves. This can be larger than the total training time,
      in which case we save once when training completes. Default 100000.
    - ``--algorithm``: The algorithm to train. This argument must be provided if you train. Must be one of
      ``PPO, SAC, TD3, DDPG, A2C, HER``.
    - ``--load_model``: The path to the model to load.
    - ``--save_model``: The directory name where the trained model will be saved. An input of "my_model", will lead to
        the model being saved under "models/<env>/my_model".
    - ``--use_muscles``: This flag switches between actuation models. By default, the spring-damper model is used. If
        this flag is set, the muscle model is used instead.
    - ``--render_video``: If this flag is set, each testing episode is recorded and saved as a video in the same
        directory as the models.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument('--env', default='roll_over',
                        choices=['reach', 'standup', 'selfbody', 'catch', 'roll_over'],
                        help='The demonstration environment to use. Must be one of "reach", "standup", "selfbody", '
                             '"catch", "roll_over"')
    parser.add_argument('--train_for', default=0, type=int,
                        help='Total timesteps of training')
    parser.add_argument('--test', action='store_true',
                        help='Test trained policy for one episode.')               
    parser.add_argument('--save_every', default=100000, type=int,
                        help='Number of timesteps between model saves')
    parser.add_argument('--algorithm', type=str,
                        default='PPO',
                        choices=['PPO', 'SAC', 'TD3', 'DDPG', 'A2C'],
                        help='RL algorithm from Stable Baselines3. NB "HER" used to be listed '
                             'here but was never dispatched, so it raised RuntimeError. Since '
                             'SB3 1.1 HER is not an algorithm but a replay buffer -- use '
                             '--her together with an off-policy algorithm instead.')
    parser.add_argument('--load_model', default=False, type=str,
                        help='Name of model to load')
    parser.add_argument('--save_model', default='model', type=str,
                        help='Name of model to save')
    parser.add_argument('--render_video', action='store_true',
                        help='Renders a video for each episode during the test run.')
    parser.add_argument('--render_video_filename', type=str, default="episode_0",
                        help="The filename (without .mp4) used to save the rendered video if " \
                        "'--render_video' is set.")
    parser.add_argument('--render_fps', type=float, default=DEFAULT_RENDER_FPS,
                        help="Frames per second of the rendered video. One env step is 10 ms, so "
                        f"100 is real time and the default {DEFAULT_RENDER_FPS:g} plays the roll "
                        "at 0.6x. Every step is written as one frame whatever the value; this "
                        "only sets the playback rate.")
    parser.add_argument('--legacy_muscle_action_space', action='store_true',
                        help="Command the muscles on the original [0, 1] instead of the default "
                             "[-1, 1]. Only for reproducing runs from before 05.09.2026: on "
                             "[0, 1] SB3's Gaussian starts with half its mass below the lower "
                             "bound, where every value means 'muscle off', so the policy's mean "
                             "collapses onto the bound and its noise does the work.")
    parser.add_argument('--use_muscle', action='store_true',
                        help='Use the muscle actuation model instead of spring-damper model if provided.')
    parser.add_argument('--roll_over_starting_position', required=False,
                        choices=['supine', 'prone', 'alternating'],
                        default='prone',
                        help='Choose the starting position of MIMo in the roll_over environment. Put '
                             'either \'supine\', \'prone\' or \'alternating\'. Default: \'prone\'.')
    parser.add_argument('--goal_achievement_function', required=False,  # Previously: --roll_over_goal_function
                        choices=['cos', 'gravity'],
                        default='cos',
                        help="Which quantity the goal is defined on. 'cos' is the scalar "
                             "rotation rho in [0, 1], read off the root free joint, with success "
                             "'rho >= desired'. 'gravity' is the 2-vector of the gravity "
                             "direction's x component in the hip and chest frames (+1 supine, -1 "
                             "prone), reconstructed from the gyroscope and the joint chain "
                             "instead of the root joint, with success a ball of radius "
                             "--gravity_goal_eps around a recorded reference posture. The two "
                             "describe the same roll -- 'gravity' averaged over the two bodies "
                             "IS rho -- but HER sees the vector, not the average, and trains "
                             "from it without --goal_low/--goal_high (14/16 seeds against 3/16). "
                             "'angle' and 'intrinsic' were removed on 26.08.2026; see "
                             "docs/roll_over.md 3.4. Default: 'cos'.")
    parser.add_argument("--cos_goal_pool", required=False, default="mean",
                        choices=["mean", "max", "min", "none"],
                        help="Sets the pooling function for the cosine goal with 'mean' as the " \
                        "default setting. Choices: mean, max, min and none. Specifying 'none' mirrors " \
                        "the 'gravity' goal, with the slight difference of us not estimating the gravity " \
                        "iteratively but instead 'cheating' it by reading it from the global state.")
    # --- 'gravity' goal function -----------------------------------------------------------
    parser.add_argument('--gravity_goal_eps', '--intrinsic_goal_eps',  # Previously: --intrinsic_goal_eps
                        default=0.15, type=float, required=False,
                        help="Success radius of the gravity goal: success is "
                             "||achieved - desired|| <= eps. In the goal's own +-1 units, "
                             "eps = 2*(1 - rho_target) per body, so 0.15 over two bodies is "
                             "about rho 0.925. Ignored by --goal_achievement_function=cos.")
    parser.add_argument('--gravity_reference_samples', '--intrinsic_reference_samples',
                        default=20, type=int, required=False,
                        help="How many ISR-free resets the prone/supine reference goals are "
                             "averaged over. One reset would pin the goal to a single draw of "
                             "the initial joint noise, and MIMo would be scored on reproducing "
                             "that draw. Ignored by --goal_achievement_function=cos.")
    # 25.08.2026 See MIMoRollOverEnv.__init__ for the measurement this comes out of.
    parser.add_argument('--goal_tolerance', default=None, type=float, required=False,
                        help="Turn the scalar success test into a band: success is "
                             "|achieved - desired| <= goal_tolerance instead of "
                             "achieved >= desired, and the fixed full-roll goal becomes 1.0 "
                             "instead of 0.95. The real task is unchanged (rho is capped at 1.0, "
                             "so |rho-1|<=0.05 IS rho>=0.95); what changes is the reward of the "
                             "goals HER relabels onto, which is the point. 0.05 matches the "
                             "0.15 radius --goal_achievement_function=gravity uses over two "
                             "bodies. 'cos' only -- 'gravity' is a point goal already, and "
                             "combining the two raises. Default: unset (threshold).")
    parser.add_argument('--roll_over_model_path_auto', action='store_true',
                        help="""If set, the path of the model for the roll_over environment
is automatically set to the following:
- Folder structure models/roll_over/<date>/<starting_position>
- The name of the model is <date>_<starting_position>_<reward_function>_<--save_model suffix>
'--save_model' is used as a suffix in model names.
An example is '251206_prone_linear_1e6_test'
""")
    parser.add_argument('--render_actuations', action='store_true',
                        help="Render plot of muscle actuations additionally to scene video.")
    parser.add_argument('--log_actuations', action='store_true',
                        help="Create a .csv log file of actuations of all actuators per step of the environment.")
    parser.add_argument('--nopen', action='store_true',
                        help="Disable action penalty in reward function.")
    parser.add_argument('--lr', required=False, default=3e-4, type=float,
                        help="Learning rate. Default 1e-3 for PPO algorithm. Only used for PPO algorithm.")
    # 13.09.2026 PPO update-size knobs, added for the muscle-model sweep. All default to None,
    # i.e. SB3's own defaults, so every stored run reloads with exactly what it trained on.
    #
    # They exist because the muscle model's 92-dim action space breaks PPO's trust region where
    # the 46-dim spring-damper one does not. The importance ratio is a PRODUCT over action
    # dimensions, so the same per-dimension drift produces a far larger joint ratio at 92 dims,
    # and clipping at 0.2 then catches nearly every sample. Measured on
    # 26-09-08_supine_muscle_metabolicpen50_4e6: clip_fraction 0.5-0.9 where healthy PPO sits at
    # 0.1-0.2, and approx_kl typically 0.1-1.2 with spikes to 568 where healthy is ~0.01. The
    # '..._entcoef_logstdinit_actionbias' variant is the same pathology taken to its conclusion:
    # clip_fraction 0.997, approx_kl up to 1e12, std driven to 0.09 and ep_rho_max_mean falling
    # from 0.72 back to 0.06 in all six seeds.
    parser.add_argument('--batch_size', default=None, type=int,
                        help="PPO minibatch size. SB3's default is 64. What it actually controls "
                             "is how many gradient steps one rollout pays for: "
                             "'n_epochs * n_steps / batch_size', i.e. 320 at the defaults "
                             "(10 * 2048 / 64). --batch_size=256 makes that 80, which is the "
                             "direct way to shrink how far the policy moves per rollout. SB3 "
                             "warns if n_steps is not a multiple of it. SAC/TD3/DDPG take it "
                             "too, as the size of the minibatch sampled from the replay buffer "
                             "(SB3 default 256); the other flags below are PPO-only.")
    parser.add_argument('--n_steps', default=None, type=int,
                        help="PPO rollout length per update. SB3's default is 2048, which at "
                             "--episode_steps=500 is only ~4 episodes of on-policy data behind "
                             "each policy update -- a thin sample for a 92-dim muscle policy. "
                             "Raising it lowers gradient variance at the cost of updates per "
                             "step. Only applies to a fresh model: a checkpoint's rollout buffer "
                             "is already allocated, so --load_model keeps the stored value.")
    parser.add_argument('--n_epochs', default=None, type=int,
                        help="PPO passes over each rollout. SB3's default is 10. Together with "
                             "--batch_size this is the update-size knob; lowering it to 4-5 is "
                             "the cheapest way to cut approx_kl if a run's clip_fraction sits "
                             "above 0.3.")
    parser.add_argument('--clip_range', default=None, type=float,
                        help="PPO's policy-ratio clip. SB3's default is 0.2, tuned on MuJoCo "
                             "tasks with far fewer action dimensions than the muscle model's 92.")
    parser.add_argument('--target_kl', default=None, type=float,
                        help="Stop a rollout's epoch loop early once approx_kl exceeds "
                             "1.5 * target_kl. Unset (SB3's default) means no limit at all, "
                             "which is how the muscle runs reached approx_kl 568. 0.01-0.03 is "
                             "the usual range; it is the one knob that bounds the damage a bad "
                             "rollout can do rather than making every update smaller.")
    parser.add_argument('--net_arch', default=None, type=parse_net_arch,
                        help="Hidden layer widths for actor and critic, comma-separated, e.g. "
                             "'256,256'. Unset is SB3's default for MultiInputPolicy, "
                             "dict(pi=[64, 64], vf=[64, 64]), which is what every stored run "
                             "used. Only applies to a fresh model -- a checkpoint carries its "
                             "own architecture and SB3 raises if asked to load into another one.")
    parser.add_argument('--buffer_size', default=300_000, type=int,
                        help="Replay buffer size for the off-policy algorithms (SAC/TD3/DDPG). "
                             "Must stay well below the SB3 default of 1e6: one roll_over observation "
                             "is 379 floats across 5 keys and the buffer holds obs AND next_obs, so "
                             "1e6 needs 6.06 GB at float64 on a machine with ~6 GB free. The default "
                             "300k needs 1.82 GB and holds 600 episodes of 500 steps. "
                             "Ignored by PPO/A2C.")
    parser.add_argument('--train_freq', default=1, type=int,
                        help="Off-policy only: env steps between gradient updates. The SB3 default "
                             "of 1 means one gradient step per env step, which is what makes SAC far "
                             "slower per env step than PPO. Raise it to trade sample efficiency for "
                             "wallclock. Ignored by PPO/A2C.")
    parser.add_argument('--her', action='store_true',
                        help="Use Hindsight Experience Replay. Requires an off-policy "
                             "--algorithm (SAC/TD3/DDPG). Forces "
                             "--achieved_goal_in_observation on, since HER needs that key.")
    parser.add_argument("--n_sampled_goal", type=int, default=4,
                        help="Number of virtual transitions inserted into the replay buffer by HER.")
    parser.add_argument('--sparse_reward', action='store_true',
                        help="Reward 0 on reaching the goal and -1 otherwise, instead of PBRS or "
                             "distance shaping. This is the point of the HER experiments: it "
                             "removes the hand-designed rotation shaping. The action penalty "
                             "still applies unless --nopen.")
    parser.add_argument('--goal_low', default=None, type=float,
                        help="Sample the target rotation uniformly from [--goal_low, "
                             "--goal_high] each episode instead of using a fixed target. HER "
                             "needs goal variation, otherwise the policy never learns to "
                             "condition on the goal. Evaluate with a fixed 0.95 regardless.")
    parser.add_argument('--goal_high', default=None, type=float,
                        help="Upper end of the sampled goal range. Must be given with --goal_low.")
    parser.add_argument('--eval_every', default=0, type=int,
                        help="Run a deterministic evaluation every N steps (0 = off) under the "
                             "protocol of eval_rollover.py: ISR off, goal pinned to 0.95, "
                             "episodes not cut short. Logs 'eval/*' and saves "
                             "'model_best.zip' at the peak. Costs a second environment "
                             "(~3.6 GB RSS) and about 4 %% wall clock at the defaults.")
    parser.add_argument('--eval_episodes', default=20, type=int,
                        help="Episodes per evaluation when --eval_every is set.")
    parser.add_argument('--episode_steps', default=None, type=int,
                        help=f"Episode horizon in steps, overriding the "
                             f"{ROLL_OVER_EPISODE_STEPS}-step TimeLimit that "
                             f"mimoEnv/__init__.py registers for MIMoRollOver-v0. Only the "
                             f"roll_over environment reads this. Longer episodes give MIMo more "
                             f"time per attempt but cost proportionally more simulation per "
                             f"episode, and with --her they also lengthen the window the 'future' "
                             f"strategy samples relabelled goals from. Stored in data.yml, so "
                             f"eval_rollover.py evaluates a run at the horizon it was trained on.")
    parser.add_argument('--no_done_active', action='store_true',
                        help="Do not terminate the episode on success; run the full episode. "
                             "Recommended with --her: a relabelled goal is reached mid-episode "
                             "in a trajectory that kept going, so the virtual transition is not "
                             "marked terminal and the critic bootstraps past it. The Fetch envs "
                             "HER was designed on never terminate either, and this module's own "
                             "docstring describes fixed-length episodes.")
    parser.add_argument('--pbrs', action='store_true',
                        help="Use PBRS in roll_over reward shaping.")
    parser.add_argument('--pbrs_w', default=100, type=float,
                        help="Potential difference weighting in PBRS.")
    parser.add_argument('--isr', action='store_true',
                        help="Use Initial State Randomization. NOT a default -- it is off in "
                             "every headline roll-over configuration and inflates rho_max, "
                             "because on a hard floor the landing alone completes a roll "
                             "started past ~45 deg. Pass it only for the looking-reward "
                             "experiments, which need it.")
    # 02.09.2026 The support surface as an experimental variable. All three default to None,
    # which leaves the floor exactly as the scenes compile it.
    parser.add_argument('--floor_softness', default=None, type=float, required=False,
                        help="Contact time constant of the floor in seconds (solref[0]). "
                             "Larger is softer: 0.05 sinks ~1.2 mm, 0.10 sinks ~4.5 mm, "
                             "against 0.11 mm for the default rigid floor. The scalar axis to "
                             "sweep. Omit for the current hard floor.")
    parser.add_argument('--floor_friction', default=None, type=float, required=False,
                        help="Sliding friction coefficient of the floor (baseline 1.0). "
                             "Independent of --floor_softness: MuJoCo's Coulomb friction is "
                             "area-independent, so sinking in buys no grip by itself.")
    parser.add_argument('--floor_solimp_width', default=None, type=float, required=False,
                        help="Penetration depth over which the floor contact ramps from soft "
                             "to firm (solimp[2], baseline 0.001). Turns the linear spring of "
                             "--floor_softness into a progressive, foam-like response; 0.03 "
                             "gives a ~13.5 mm mat-like indentation.")
    # 04.10.2026 Incline of the floor, constant over the whole run.
    parser.add_argument('--slope', default=0.0, type=float, required=False,
                        help="Incline of the floor in degrees, -90 to 90 (default 0, the level "
                             "floor). The slope runs across MIMo's rolling direction: positive "
                             "rises towards his left, so rolling left is uphill and rolling "
                             "right downhill; negative is the mirror image. rho stays measured "
                             "against the floor, not against true vertical.")
    # 11.10.2026 Start noise and the seed of the start states.
    parser.add_argument('--init_noise', default=None, type=float, required=False,
                        help="Half-width in DEGREES of the uniform noise added to every joint "
                             "at reset. Unset is the historical +-0.01 rad (0.573 deg). Values "
                             "are clipped to the joint limits.")
    # 27.10.2026 Arms straight along the trunk at reset.
    parser.add_argument('--arms_at_sides', action='store_true',
                        help="Start with both arms straight along the trunk, in both postures, "
                             "instead of the ~44 deg spread the reset otherwise produces. The "
                             "shoulder abduction is the smallest that keeps each arm 2 mm clear "
                             "of the trunk, recomputed per morphological age.")
    # 17.10.2026 Sensorimotor delays, in env steps (10 ms each).
    parser.add_argument('--sensory_delay', default=0, type=int, required=False,
                        help="Delay of every observation in env steps (10 ms each). The policy "
                             "sees the sensors -- achieved_goal included, since that stands "
                             "for MIMo's own estimate of his posture -- from this many steps "
                             "ago; desired_goal is not delayed. The first steps of an episode "
                             "repeat the reset observation. Default 0, no delay.")
    parser.add_argument('--motor_delay', default=0, type=int, required=False,
                        help="Delay of every action in env steps (10 ms each): an action is "
                             "applied this many steps after the policy sent it, and the first "
                             "steps of an episode apply the neutral action. Default 0.")
    parser.add_argument('--init_seed', default=None, type=int, required=False,
                        help="Seed of the start states: with the same seed the same sequence "
                             "of start episodes comes up, in training and in --test. Seeds the "
                             "environment only, not the network initialisation or the action "
                             "sampling. Unset is unseeded, as before.")
    # 15.10.2026 The seed of the initial network weights, and nothing else.
    parser.add_argument('--net_seed', default=None, type=int, required=False,
                        help="Seed of the initial network weights: runs with the same value "
                             "start from bit-identical weights. torch is reseeded from fresh "
                             "entropy right after the model is built, so action sampling, "
                             "minibatch order and the start states (see --init_seed) still "
                             "differ between runs. Ignored with --load_model. Unset is "
                             "unseeded, as before.")
    # 06.10.2026 The inclined device of Siegel et al. (2024). Both unset is no device.
    parser.add_argument('--seatback_angle', default=None, type=float, required=False,
                        help="Put MIMo in the two-panel device of Siegel et al. (2024) and "
                             "raise the panel under his trunk and head by this many degrees "
                             "(the paper used 0, 10, 18 and 28). Giving only one of the two "
                             "angles sets the other to 0. Supine only.")
    parser.add_argument('--base_angle', default=None, type=float, required=False,
                        help="Like --seatback_angle, for the panel under the legs (the paper "
                             "used 0 with a 0 seatback and 15 otherwise).")
    parser.add_argument('--obs_norm', action='store_true', default=False,
                        help="Use observation normalization.")
    parser.add_argument('--touch', action='store_true', default=False,
                        help="Use touch observation")
    parser.add_argument('--achieved_goal_in_observation', action='store_true', default=False)
    parser.add_argument('--pen_factor', default=0.02, type=float, required=False,  # Previously, '--pen_fac'
                        help="Penalization factor when action penalization is active.")
    parser.add_argument('--pen_metabolic', default=False, action='store_true', required=False,
                        help="Pay the actuation model's own cost() -- a capacity-weighted mean of "
                             "squared commands -- instead of the flat sum of squared commands. "
                             "--pen_factor still applies; note cost() is <= 1/n_channels, so the "
                             "same factor gives a ~2100x smaller penalty. Off by default: every "
                             "stored run trained against the flat penalty.")
    parser.add_argument('--freeze_leg', default=False, action='store_true', required=False,
                        help="Freezes leg.")
    parser.add_argument('--freeze_arm', default=False, action='store_true', required=False,
                        help="Freezes arm.")
    parser.add_argument('--missing_limb', default=None, type=missing_limb_arg, required=False,
                        metavar='LIMB[+LIMB...]',
                        help="Train MIMo with limbs missing. One limb (%s), a group "
                             "(%s), or any combination of them joined with '+' -- for example "
                             "'--missing_limb=left_arm+right_leg'. Order does not matter and "
                             "the value is normalised, so 'left_arm+left_leg' and 'left_side' "
                             "are the same run. See --missing_limb_mode for how they are "
                             "removed."
                             % (', '.join(sorted(LIMBS)), ', '.join(sorted(LIMB_GROUPS))))
    parser.add_argument('--missing_limb_mode', default='cut', type=str,
                        choices=list(MISSING_LIMB_MODES),
                        help="How the limb is removed. 'cut' (default) really deletes it: the "
                             "body subtree, its joints, actuators and sensors are gone and the "
                             "spaces shrink (46 -> 38 actuators, 305 -> 253 proprioception "
                             "values for one limb). Use this to TRAIN a policy that never had "
                             "the limb. 'ghost' removes only the physics -- mass, inertia and "
                             "collisions -- and keeps the joints, actuators and sensors, so "
                             "the spaces are unchanged and an intact-trained policy can be "
                             "loaded onto it. Use this for TRANSFER (--load_model, or "
                             "zero-shot via eval_rollover.py). A cut model cannot take an "
                             "intact policy: SB3 refuses with 'Observation spaces do not "
                             "match'. The cut scenes are pre-generated by "
                             "mimoEnv/assets/roll_over/generate_amputated_scenes.py.")
    parser.add_argument('--ghost_obs', default='rest', type=str, choices=['rest', 'zero'],
                        help="Ghost mode only: what proprioception reports for the missing "
                             "limb. 'rest' (default) the values measured on the INTACT body at "
                             "rest, 'zero' a constant 0. 'rest' keeps a zero-shot transfer "
                             "from also measuring the distribution shift -- 'robot:left_knee' "
                             "rests at -0.115 rad, not at 0. Measured: an intact PPO policy on "
                             "missing_limb=left_arm reaches 30 %% full roll with 'rest' "
                             "against 10 %% with 'zero'.")
    parser.add_argument('--ghost_reference_samples', default=20, type=int,
                        help="Ghost mode only: how many ISR-free resets the rest pose for "
                             "--ghost_obs=rest is averaged over.")
    parser.add_argument('--side_lying', default=False, action='store_true', required=False,
                        help="Yields success already at side lying instead of making MIMo " \
                        "do the full rollover.")
    # Frame 1: Start
    # Frame 2: 45° mean rollover
    # Frame 3: Side Lying
    # Frame 4: Roll Over - Final Image
    parser.add_argument('--log_obs', default=None, action=argparse.BooleanOptionalAction,
                        help="Write 'episode_<n>_obs.csv' next to the rendered video: one row per "
                             "step with every 'robot:*' joint angle in degrees, the six vestibular "
                             "sensors, rho / hip_deg / chest_deg, and the gravity vector rotated "
                             "into the hip frame. Defaults to following --render_video, so a video "
                             "always ships with the numbers behind it. Pass --no-log_obs to "
                             "suppress. Describes the invocation, so not stored in data.yml.")
    # 08.09.2026 MIMo's textures are 1023.86 MB of a 1024.0 MB model -- seven emotion faces at
    # 2500x15000 that the roll-over experiment never displays, plus the sleeve and trouser cube
    # maps. Dropping them makes one env cost 1.8 GB instead of 3.7 and an embodiment swap 26 ms
    # instead of 937, with bit-identical physics. Off automatically whenever something renders.
    parser.add_argument('--keep_textures', default=False, action='store_true', required=False,
                        help="Keep MIMo's full-resolution textures during training. They are "
                             "dropped by default (1.02 GB per env, 99.99 %% of the compiled "
                             "model, bit-identical physics) and kept automatically whenever "
                             "anything renders -- --test, --render_video, --render_frames or "
                             "--vision. Pass this only to render from inside a training run.")
    parser.add_argument('--render_frames', default=False, action='store_true', required=False,
                        help="Renders many frames - including the final image of the episode in testing - "
                        " and saves them as 'frame_{1-5}.png'.")
    # 08.09.2026 'float', not 'int'. The age used to select one of 16 pre-generated scenes and
    # was therefore restricted to 1, 3, 6 and 9; MIMo is now grown to the requested age in
    # memory, so anything between 0 and 24 works. A stored run reloads unchanged -- yaml writes
    # 9 and 'float(9) == 9'.
    parser.add_argument('--morph_age', default=9.0, required=False, type=float,
                        help="MIMo's morphological (body) age in months, 0 to 24. "
                             "Fractional ages are allowed. Default: 9.")
    parser.add_argument('--physio_age', default=9.0, required=False, type=float,
                        help="MIMo's physiological (actuation) age in months, 0 to 24. "
                             "Fractional ages are allowed. Default: 9.")
    parser.add_argument('--save_intermediate', action='store_true', help="Save intermediate model at reaching " \
                        "90% side lying success rate.")
    parser.add_argument('--mgc', type=str,
                        choices=['growth', 'inverse', 'stochastic', 'none'],
                        default='none',
                        help="Morphological Growth Curriculum-Strategy: growth=1M->9M, " \
                            "inverse=9M->1M, stochastic=a random age of the ladder per rung " \
                            "(--mgc_stages rungs, drawn from --mgc_seed), none=Baseline")
    # 30.10.2026 '--mgc_stochastic_interval' (default 20000) is gone: '--mgc=stochastic' now
    # draws one age per rung of the same ladder, so '--mgc_stages' sets how often it changes.
    # 08.09.2026 The ladder used to be fixed at [1, 3, 6, 9] because those were the ages with a
    # pre-generated scene. MIMo is now grown in memory, so it can be as fine as wanted.
    parser.add_argument('--mgc_stages', type=int, default=None,
                        help="Number of ages the morphological curriculum steps through, spread "
                             "evenly from 1 to 9 months. Default (unset) is the historical "
                             "ladder [1, 3, 6, 9], which is what every stored MGC run used. "
                             "Either way the ladder is spread over --train_for, so e.g. 30 at "
                             "1M steps gives near-continuous growth at ~33k steps per stage.")
    # 11.09.2026 Infant growth is neither periodic nor even: Lampl, Veldhuis & Johnson (1992) find
    # length accrues in <= 24 h saltations of variable size, separated by stasis of variable
    # length. Both are allowed here as a CV around the ladder above; at 0 (the default) the ladder
    # is the periodic one bit for bit. The curve each run draws goes into 'mgc.yml' in the run
    # directory, not into 'data.yml'.
    parser.add_argument('--mgc_interval_cv', type=float, default=0.0,
                        help="Aperiodicity of --mgc=growth|inverse: coefficient of variation of "
                             "the time spent on each rung (mean-1 gamma, renormalised so the "
                             "ladder still spans --train_for). 0 (default) is periodic. "
                             "Reference: Lampl et al. (1992) stasis between saltations, "
                             "11.9 +- 6.5 days, i.e. 0.55.")
    parser.add_argument('--mgc_jump_cv', type=float, default=0.0,
                        help="Variance of --mgc=growth|inverse: coefficient of variation of each "
                             "rung's age increment around the ladder's own (mean-1 gamma, "
                             "renormalised so MIMo still ends at the last age). 0 (default) is "
                             "the even ladder. Reference: Lampl et al. (1992) saltation amplitude, "
                             "0.95 +- 0.30 cm, i.e. 0.32.")
    parser.add_argument('--mgc_seed', type=int, default=0,
                        help="Seed for --mgc_interval_cv/--mgc_jump_cv and for the ages "
                             "--mgc=stochastic draws. The three draw from "
                             "independent streams, so changing one CV leaves the other's "
                             "realisation unchanged. Give each run of a sweep its own (e.g. the "
                             "run index) unless every seed is meant to share one growth pattern.")
    # 20.10.2026 The ladder's range, in days of age (30 days per month). Lampl (1993) reports his
    # infants by day, so this is what lets a run grow over exactly one infant's measured window,
    # e.g. Case 1 with --mgc_start_day=90 --mgc_end_day=218 --mgc_stages=14 (13 saltations).
    parser.add_argument('--mgc_start_day', type=float, default=None,
                        help="First age of the --mgc ladder in days of age (30 days = 1 month). "
                             "Default (unset): day 30, i.e. 1 month. Needs --mgc_stages.")
    parser.add_argument('--mgc_end_day', type=float, default=None,
                        help="Last age of the --mgc ladder in days of age (30 days = 1 month). "
                             "Default (unset): day 270, i.e. 9 months. Needs --mgc_stages. Set "
                             "--morph_age/--physio_age to the same age (days / 30), or evaluation "
                             "scores a body the curriculum never ended on.")
    # 05.12.2026 The curriculum used to move both ages together. This lets it move only one, the
    # other staying at its --morph_age/--physio_age: e.g. --mgc=growth --mgc_target=physio
    # --morph_age=9 trains a 9-month body whose strength grows 1 -> 9.
    parser.add_argument('--mgc_target', type=str, choices=['both', 'morph', 'physio'],
                        default='both',
                        help="Which age the --mgc curriculum moves: both (default, MIMo grows "
                             "as a whole), morph (only the body; strength stays at "
                             "--physio_age) or physio (only the strength; body stays at "
                             "--morph_age).")
    parser.add_argument('--obs_noise', type=float,
                        default=0.0,
                        help="Introduces observation noise. Adds a normal distribution with stddev " \
                        "'obs_noise' and mean 0 on top of the observation.")
    parser.add_argument('--proprio_config', type=str, default="position|velocity|torque|limits|actuation",
                        help="Proprioception config. Configure which, if any, infos are included in the proprioception observation."\
                        "The following arguments are available:\n" \
                        "- position\n" \
                        "- velocity\n" \
                        "- torque\n" \
                        "- limits\n" \
                        "- actuation\n\n" \
                        "Combine arguments using '|'.")
    parser.add_argument("--vision", action="store_true",
                        help="Enable vision observation")
                        
    
    # Parse yaml if we specified '--load_model'.
    args, remaining_argv = parser.parse_known_args()

    if args.load_model:
        yaml_data = load_model_yaml(args.load_model)
        if yaml_data:
            parser.set_defaults(**yaml_data)
    
    args = parser.parse_args()
    load_model = args.load_model
    env_name = args.env
    algorithm = args.algorithm
    save_model = args.save_model        # not in yaml
    save_every = args.save_every        # not in yaml
    train_for = args.train_for          # in yaml as 'num_train', but is not loaded when loading model.
    should_test = args.test             # not in yaml
    render = args.render_video          # not in yaml
    use_muscle = args.use_muscle
    muscle_action_space = 'unit' if args.legacy_muscle_action_space else 'symmetric'
    roll_over_starting_position = args.roll_over_starting_position  # not in yaml
    roll_over_model_path_auto = args.roll_over_model_path_auto      # not in yaml
    render_actuations = args.render_actuations
    log_actuations = args.log_actuations
    nopen = args.nopen
    learning_rate = args.lr
    pbrs = args.pbrs
    pbrs_w = args.pbrs_w
    isr = args.isr
    observation_normalization = args.obs_norm
    touch = args.touch
    achieved_goal_in_observation=args.achieved_goal_in_observation
    pen_factor = args.pen_factor
    pen_metabolic = args.pen_metabolic
    goal_function = args.goal_achievement_function
    freeze_arm = args.freeze_arm
    freeze_leg = args.freeze_leg
    missing_limb = args.missing_limb
    missing_limb_mode = args.missing_limb_mode
    ghost_obs = args.ghost_obs
    side_lying = args.side_lying
    render_frames = args.render_frames
    # Textures are needed only by something that looks at the model. Resolved from the flags
    # rather than left to the user, because forgetting it does not raise -- it renders MIMo in
    # flat colours, and under --vision it would feed the policy those flat colours silently.
    renders_something = (should_test or render or render_frames or args.render_actuations
                         or args.vision or args.keep_textures)
    strip_textures = not renders_something
    print(f"Textures: {'kept' if renders_something else 'stripped'} "
          f"({'something renders' if renders_something else 'nothing renders; saves ~1.9 GB/env'})")
    morph_age = args.morph_age
    physio_age = args.physio_age
    save_intermediate = args.save_intermediate
    use_her = args.her
    sparse_reward = args.sparse_reward
    goal_low = args.goal_low
    goal_high = args.goal_high
    done_active = not args.no_done_active
    # SB3's SAC default. Not a flag any more: every stored run used it, and under --her it is
    # overridden below anyway because HerReplayBuffer cannot sample before an episode is done.
    learning_starts = 100



    # The horizon actually in force. gym.make's 'max_episode_steps' overrides the TimeLimit from
    # the registration, so everything downstream has to read this rather than the constant.
    episode_steps = args.episode_steps if args.episode_steps is not None \
        else ROLL_OVER_EPISODE_STEPS

    if args.episode_steps is not None:
        if env_name != 'roll_over':
            raise ValueError(
                f"--episode_steps is only implemented for roll_over, got --env={env_name}. The "
                f"other environments keep the horizon from their registration.")
        if args.episode_steps < 1:
            raise ValueError(f"--episode_steps must be at least 1, got {args.episode_steps}.")

    if use_her:
        if algorithm not in OFF_POLICY_ALGORITHMS:
            raise ValueError(
                f"--her needs an off-policy algorithm to attach the replay buffer to, got "
                f"--algorithm={algorithm}. Use one of {', '.join(OFF_POLICY_ALGORITHMS)}.")
        # HerReplayBuffer reads next_obs['achieved_goal'], so the key has to be in the
        # observation. Forcing it here rather than erroring keeps the CLI usable.
        if not achieved_goal_in_observation:
            print("--her set: enabling --achieved_goal_in_observation (required by HER).")
            achieved_goal_in_observation = True
        if done_active:
            print("Warning! --her without --no_done_active: episodes terminate on success, so "
                  "relabelled transitions are not marked terminal and the critic bootstraps "
                  "past the virtual goal.")
        # HerReplayBuffer.sample() raises until at least one episode has finished, because it
        # needs episode boundaries to pick a 'future' goal. The horizon is 'episode_steps',
        # which --episode_steps may have moved away from the registered default.
        if learning_starts <= episode_steps:
            learning_starts = 2 * episode_steps
            print(f"--her set: raising learning_starts to {learning_starts} "
                  f"(must exceed the {episode_steps}-step episode horizon).")

    if (goal_low is None) != (goal_high is None):
        raise ValueError("Provide both --goal_low and --goal_high, or neither.")

    for flag in ('sensory_delay', 'motor_delay'):
        if getattr(args, flag) < 0:
            raise ValueError(f"--{flag} must not be negative, got {getattr(args, flag)}.")
    if use_her and args.sensory_delay > 0:
        # 17.10.2026 HER relabels onto obs['achieved_goal'], which is delayed, while the env
        # pays the reward on the current one. The relabelled rewards would then not be the ones
        # the env would have paid for that goal -- a quiet inconsistency rather than an error.
        raise ValueError(
            "--sensory_delay with --her is not supported: the achieved_goal HER relabels onto is "
            "the delayed one, the reward is computed on the current one.")

    # 13.09.2026 The PPO update-size knobs have no meaning outside PPO. Say so rather than
    # accepting them silently -- a sweep script that passes --n_epochs to a SAC run and sees no
    # difference is exactly the kind of quiet no-op this file keeps a record of.
    ppo_only_set = [flag for flag in ('n_steps', 'n_epochs', 'clip_range', 'target_kl', 'net_arch')
                    if getattr(args, flag) is not None]
    if ppo_only_set and algorithm != 'PPO':
        raise ValueError(
            f"--{', --'.join(ppo_only_set)} {'is' if len(ppo_only_set) == 1 else 'are'} PPO-only, "
            f"but --algorithm={algorithm}. --batch_size is the one that applies to both.")


    if pbrs and not sparse_reward and not done_active:
        # The PBRS potential jumps to +reward_success at the goal. That is only safe while the
        # goal is terminal: with --no_done_active MIMo can leave the goal region again, and the
        # shaping term then pays pbrs_w * (-reward_success), i.e. about -50000 at the defaults.
        # Measured: potential 500.0 inside the goal, -0.01 just outside, reward -50001.0.
        # It blows the critic up (critic_loss ~ 2.8e7 within 1000 updates).
        raise ValueError(
            "--pbrs with --no_done_active is unsound: the potential is discontinuous at the "
            "goal, so leaving the goal region pays about -pbrs_w * reward_success (~-50000) and "
            "the critic diverges. Use --pbrs with terminating episodes (drop --no_done_active), "
            "or use --sparse_reward, which has no potential to be discontinuous.")

    proprio_params = DEFAULT_PROPRIOCEPTION_PARAMS

    if args.proprio_config is not None:
        if len(args.proprio_config) == 0:
            proprio_params = None
        else:
            proprio_params["components"] = parse_proprio(args.proprio_config)

    if freeze_arm or freeze_leg:
        print("Warning! Some limbs are frozen.")

    actuation_model = MuscleModel if use_muscle else SpringDamperModel

    if algorithm == 'PPO':
        from stable_baselines3 import PPO as RL
    elif algorithm == 'SAC':
        from stable_baselines3 import SAC as RL
    elif algorithm == 'TD3':
        from stable_baselines3 import TD3 as RL
    elif algorithm == 'DDPG':
        from stable_baselines3 import DDPG as RL
    elif algorithm == 'A2C':
        from stable_baselines3 import A2C as RL
    else:
        raise RuntimeError("Algorithm not defined. Please provide a valid algorithm name.")

    env_names = {"reach": "MIMoReach-v0",
                 "standup": "MIMoStandup-v0",
                 "selfbody": "MIMoSelfBody-v0",
                 "catch": "MIMoCatch-v0",
                 "roll_over": "MIMoRollOver-v0"}

    # We use the same model folder when loading a model. This is for example when we want to extend the
    # training from 1e6 steps to 2e6 steps and so on. In case we do not want that, we specify
    # 'roll_over_model_path_auto' parameter and then save it as a separate model.
    if roll_over_model_path_auto or not load_model:
        if env_name == 'roll_over' and roll_over_model_path_auto:
            date_str_yymmdd = datetime.today().strftime('%y-%m-%d')
            save_model_suffix = save_model
            save_model = date_str_yymmdd +\
                "_" + roll_over_starting_position +\
                "_" + save_model_suffix
            save_dir = os.path.join("models", env_name, date_str_yymmdd, roll_over_starting_position, save_model)
            print("Saving model under '" + save_dir + "'")
        else:
            save_dir = os.path.join("models", env_name, save_model)

        if not os.path.exists(save_dir):
            print("Creating folders for model save path '" + save_dir + "'")
            os.makedirs(save_dir)
    else:
        save_dir = os.path.abspath(os.path.dirname(load_model))
        print(f"Saving to save_dir {save_dir}.")

    # wrapped_env = None
    # Set render size to 480, because babybench used this render size
    # and we copy-pasted the utils from there.
    render_height = 720 if render_actuations else 480

    # 15.12.2025 Added 'done_active=True' to allow environment termination
    # when we reached a goal state.
    if env_name == 'roll_over':
        if proprio_params:
            print(f"Using proprioception parameters: " + ','.join(proprio_params["components"]))
        else:
            print(f"Not using proprioception")
        env = gym.make(env_names[env_name], actuation_model=actuation_model,
            # Overrides the TimeLimit from the registration. Passing the registered default back
            # in is a no-op, so this is safe when --episode_steps was not given.
            max_episode_steps=episode_steps,
            starting_position=roll_over_starting_position,
            width=480, # always 480 regardless whether we render actuations or not.
            height=render_height,
            nopen=nopen,
            isr=isr,
            pbrs=pbrs,
            render_mode='rgb_array',
            touch_params=ROLL_OVER_TOUCH_PARAMS if touch else None,
            achieved_goal_in_observation=achieved_goal_in_observation,
            proprio_params=proprio_params,
            pbrs_w=pbrs_w,
            pen_factor=pen_factor,
            pen_metabolic=pen_metabolic,
            goal_function=goal_function,
            gravity_goal_eps=args.gravity_goal_eps,
            gravity_reference_samples=args.gravity_reference_samples,
            goal_tolerance=args.goal_tolerance,
            freeze_leg=freeze_leg,
            freeze_arm=freeze_arm,
            missing_limb=missing_limb,
            missing_limb_mode=missing_limb_mode,
            ghost_obs=ghost_obs,
            ghost_reference_samples=args.ghost_reference_samples,
            success_at_side_lying=side_lying,
            sparse_reward=sparse_reward,
            goal_low=goal_low,
            goal_high=goal_high,
            done_active=done_active,
            age_physio=physio_age,
            age_morph=morph_age,
            floor_softness=args.floor_softness,
            floor_friction=args.floor_friction,
            floor_solimp_width=args.floor_solimp_width,
            slope=args.slope,
            init_noise_deg=args.init_noise,
            arms_at_sides=args.arms_at_sides,
            sensory_delay=args.sensory_delay,
            motor_delay=args.motor_delay,
            seatback_angle=args.seatback_angle,
            base_angle=args.base_angle,
            cos_goal_pool=args.cos_goal_pool,
            muscle_action_space=muscle_action_space,
            strip_textures=strip_textures,
            vision_params=DEFAULT_VISION_PARAMS if args.vision else None)
        # if log_actuations:
        #     wrapped_env = MIMoRollOverWrapper(env, log_file=os.path.join(save_dir,"actuation_log.csv"))
        # else:
        #     wrapped_env = env
    else:
        env = gym.make(env_names[env_name], actuation_model=actuation_model,
            width=480,
            height=render_height)
        
    obs, _ = env.reset(seed=args.init_seed)

    # Wrap in noisy observation wrapper (optional).
    # Target keys are all keys except for 'achieved_goal' and 'desired_goal', because we do not want to add noise to those.
    if args.obs_noise > 0.0:
        env = GaussianNoiseObsWrapper(env, noise_std=args.obs_noise,
                                      target_keys=[key for key in obs.keys() if key not in ['achieved_goal', 'desired_goal']])

    if observation_normalization:
        mean_dict, std_dict = load_observation_normalization_dict(obs)
        if mean_dict:
            env.observation_normalization_mean = mean_dict
            env.observation_normalization_std = std_dict

    # 13.09.2026 The PPO update-size knobs. Only what was actually passed goes in, so an
    # unset flag leaves SB3's own default in place and nothing about a stored run changes.
    ppo_kwargs = {}
    for flag in ('batch_size', 'n_steps', 'n_epochs', 'clip_range', 'target_kl'):
        value = getattr(args, flag)
        if value is not None:
            ppo_kwargs[flag] = value

    # 15.10.2026 '--net_seed': seed torch for the construction of the policy only. Weights are
    # initialised on the CPU before SB3 moves them to the device, so the same seed gives the
    # same weights on a GPU host too. Without '--net_seed' torch keeps its per-process random
    # seed and nothing changes.
    if args.net_seed is not None and not load_model:
        torch.manual_seed(args.net_seed)

    # load pretrained model or create new one
    # Set learning rate for PPO algorithm.
    if algorithm=='PPO':
        if load_model:
            # SB3's 'load' ends in 'model.__dict__.update(kwargs)', which is fine for the plain
            # scalars but wrong for two of these. 'n_steps' sizes the rollout buffer, which
            # '_setup_model' has already allocated from the checkpoint's own value, so writing a
            # different one would desync the buffer from the collector. 'net_arch' is part of
            # 'policy_kwargs', which 'load' compares against the stored architecture and raises
            # on -- the weights in the zip have a shape. Both therefore stay as trained, and say
            # so rather than appearing to take effect.
            load_kwargs = {key: value for key, value in ppo_kwargs.items() if key != 'n_steps'}
            # 'clip_range' is a schedule inside PPO ('self.clip_range(progress)'), not a float,
            # so a raw float through '__dict__.update' would be called and raise on the first
            # update. Everything else is a plain attribute.
            if 'clip_range' in load_kwargs:
                from stable_baselines3.common.utils import get_schedule_fn
                load_kwargs['clip_range'] = get_schedule_fn(load_kwargs['clip_range'])
            model = RL.load(load_model, env,
                            tensorboard_log=save_dir,
                            learning_rate=learning_rate,
                            verbose=1,
                            **load_kwargs)
            # Report the two only when they would actually have changed something. Reloading a
            # run replays its own 'data.yml' into the defaults, so a bare equality against None
            # would fire on every continued run and say the opposite of the truth.
            stored_arch = (model.policy_kwargs or {}).get('net_arch')
            for flag, current, stored in (('n_steps', args.n_steps, model.n_steps),
                                          ('net_arch', args.net_arch, stored_arch)):
                if current is not None and current != stored:
                    print(f"Note: --{flag}={current} is ignored with --load_model; the "
                          f"checkpoint was built with {stored} and that is what continues. "
                          f"Start a fresh run to change it.")
        else:
            policy_kwargs = {} if args.net_arch is None else dict(net_arch=args.net_arch)
            model = RL("MultiInputPolicy", env,
                    tensorboard_log=save_dir,
                    learning_rate=learning_rate,
                    policy_kwargs=policy_kwargs,
                    verbose=1,
                    **ppo_kwargs)
        # The quantity the sweep is actually varying: how many gradient steps one rollout of
        # on-policy data pays for. 320 at SB3's defaults, and the reason --batch_size and
        # --n_epochs are not independent axes.
        print(f"PPO: n_steps={model.n_steps}, batch_size={model.batch_size}, "
              f"n_epochs={model.n_epochs}, target_kl={model.target_kl} -> "
              f"{model.n_epochs * model.n_steps // model.batch_size} gradient steps per rollout.")
    elif algorithm in OFF_POLICY_ALGORITHMS:
        # Off-policy algorithms keep a replay buffer, which PPO/A2C do not. Its size must be
        # passed explicitly: SB3 defaults to 1e6 transitions, and with this environment's
        # 379-float Dict observation stored twice (obs + next_obs) that is 6.06 GB at float64 --
        # more than the machine has free, so the default OOMs before training starts.
        replay_buffer_class = None
        replay_buffer_kwargs = None
        if use_her:
            from stable_baselines3 import HerReplayBuffer
            replay_buffer_class = HerReplayBuffer
            replay_buffer_kwargs = dict(
                # The HER paper's own defaults, and what every stored run used.
                n_sampled_goal=args.n_sampled_goal,
                goal_selection_strategy='future',
                # Not optional. The roll_over reward splits into a goal-dependent success term
                # and two goal-INDEPENDENT terms (the action penalty, and the previous achieved
                # goal that the PBRS difference needs). Those two ride in the info dict, so if
                # HER does not copy it, the penalty silently drops to zero in every virtual
                # transition and PBRS cannot be recomputed at all.
                copy_info_dict=True,
            )

        if load_model:
            model = RL.load(load_model, env, buffer_size=args.buffer_size)
        else:
            # 18.08.2026 'learning_rate' was missing here: --lr was silently ignored for every
            # off-policy run and SB3's default of 3e-4 applied instead. It happens to equal the
            # default of --lr, so every run so far is unaffected -- but --lr=1e-4 would have
            # trained at 3e-4 while data.yml recorded 1e-4.
            off_policy_kwargs = dict(
                tensorboard_log=save_dir,
                learning_rate=learning_rate,
                buffer_size=args.buffer_size,
                train_freq=args.train_freq,
                gradient_steps=1,
                learning_starts=learning_starts,
                replay_buffer_class=replay_buffer_class,
                replay_buffer_kwargs=replay_buffer_kwargs,
                verbose=1)
            # 13.09.2026 The one PPO knob that is also an off-policy one: it sizes the minibatch
            # drawn from the replay buffer. Only passed when asked for, so SB3's 256 stands
            # otherwise and no stored SAC run changes.
            if args.batch_size is not None:
                off_policy_kwargs['batch_size'] = args.batch_size
            model = RL("MultiInputPolicy", env, **off_policy_kwargs)
    else:
        if load_model:
            model = RL.load(load_model, env)
        else:
            model = RL("MultiInputPolicy", env,
                    tensorboard_log=save_dir,
                    verbose=1)

    if args.net_seed is not None and not load_model:
        # Leaving torch at the seeded state would hand every run with this seed the same
        # action-sampling stream as well, i.e. "same initialisation" would silently become
        # "same initialisation and same exploration noise". Back to fresh entropy.
        torch.seed()
        print(f"--net_seed={args.net_seed}: initial weights {weights_fingerprint(model.policy)}")

    # Save model metadata in model.
    yaml_data = {
        'lr': args.lr,
        'nopen': nopen,
        'pbrs': pbrs,
        'pbrs_w': pbrs_w,
        'isr': isr,
        'algorithm': algorithm,
        'num_train': train_for,
        'obs_norm': observation_normalization,
        'touch': touch,
        'pen_factor': pen_factor,
        'pen_metabolic': pen_metabolic,
        # Experiment-defining: the goal function fixes the width of the goal space, so a model
        # reloaded without it cannot even be loaded, let alone evaluated.
        'goal_achievement_function': goal_function,
        'gravity_goal_eps': args.gravity_goal_eps,
        'gravity_reference_samples': args.gravity_reference_samples,
        # Experiment-defining: it changes the success test and the value of the fixed goal, so a
        # model reloaded without it would be evaluated against a different task.
        'goal_tolerance': args.goal_tolerance,
        'freeze_leg': freeze_leg,
        'freeze_arm': freeze_arm,
        # Experiment-defining: 'cut' changes the observation and action spaces, 'ghost'
        # changes mass, inertia and collisions. A run reloaded without these would silently be
        # evaluated on a different body.
        'missing_limb': missing_limb,
        'missing_limb_mode': missing_limb_mode,
        'ghost_obs': ghost_obs,
        'ghost_reference_samples': args.ghost_reference_samples,
        # Experiment-defining: the floor is part of the task. A run trained on a compliant floor
        # and reloaded without these would be evaluated on a rigid one.
        'floor_softness': args.floor_softness,
        'floor_friction': args.floor_friction,
        'floor_solimp_width': args.floor_solimp_width,
        # 04.10.2026 Likewise: a run trained on an incline is not the level-floor experiment.
        # Absent from every data.yml written before that date, where it falls back to 0.
        'slope': args.slope,
        # 11.10.2026 Likewise: the start-state distribution is part of the task. Absent from
        # every data.yml written before that date, where None is the historical 0.01 rad.
        # '--init_seed' is deliberately not stored -- it describes the invocation.
        'init_noise': args.init_noise,
        # 27.10.2026 Likewise part of the start-state distribution. Absent from every data.yml
        # written before that date, where False is the spread-arm reset they all used.
        'arms_at_sides': args.arms_at_sides,
        # 17.10.2026 Experiment-defining: a delayed MIMo is a different agent, and a policy
        # trained with a delay and evaluated without one acts on information it never had.
        # Absent from every data.yml written before that date, where 0 is what they ran with.
        'sensory_delay': args.sensory_delay,
        'motor_delay': args.motor_delay,
        # 15.10.2026 Stored, unlike '--init_seed': the weights of this run descend from it, and
        # it is what groups runs into "same initialisation" for the variance analysis. Absent
        # from every data.yml written before that date, i.e. unseeded.
        'net_seed': args.net_seed,
        # 06.10.2026 The device. Absent from every data.yml written before that date, where
        # None is no device.
        'seatback_angle': args.seatback_angle,
        'base_angle': args.base_angle,
        'side_lying': side_lying,
        'physio_age': physio_age,
        'morph_age': morph_age,
        # 08.09.2026 The curriculum defines the run -- a model trained while its body grew from 1
        # to 9 months is not the same experiment as one trained at a fixed age, and since the
        # ladder is now free, "which ladder" is part of that. Stored runs carry neither key and
        # fall back to 'none' / the historical [1, 3, 6, 9], which is what they used.
        'mgc': args.mgc,
        'mgc_stages': args.mgc_stages,
        # 11.09.2026 The flags that draw a varied ladder, so '--load_model' redraws the same one and
        # mimolab can tell a varied run from a periodic one. The drawn curve itself is in
        # 'mgc.yml'. Stored runs carry none of the three and fall back to 0, i.e. periodic.
        'mgc_interval_cv': args.mgc_interval_cv,
        'mgc_jump_cv': args.mgc_jump_cv,
        'mgc_seed': args.mgc_seed,
        # 20.10.2026 The ladder's range in days. Stored runs carry neither and fall back to
        # None, i.e. 1 -> 9 months, which is what they used.
        'mgc_start_day': args.mgc_start_day,
        'mgc_end_day': args.mgc_end_day,
        # 05.12.2026 Which age the curriculum moves. Stored runs carry no key and fall back to
        # 'both', which is what they did.
        'mgc_target': args.mgc_target,
        'headfree': True,  # this is just a reminder for me that all models going forward can freely move their head.
        'obs_noise': args.obs_noise,
        'proprio_params': proprio_params,
        # Off-policy settings. Stored because they define the run: reloading a model trained with
        # a 300k buffer under a different --buffer_size would evaluate a different experiment.
        'buffer_size': args.buffer_size,
        'train_freq': args.train_freq,
        'learning_starts': learning_starts,
        # HER / goal settings. These define the experiment, so they must round-trip: reloading a
        # sparse-reward model under the default shaped reward would evaluate a different thing.
        'her': use_her,
        'sparse_reward': sparse_reward,
        'goal_low': goal_low,
        'goal_high': goal_high,
        'no_done_active': args.no_done_active,
        # The horizon in force, not args.episode_steps: eval_rollover.py reads this to evaluate
        # a run at the length it was trained on, and 'None' would send it back to the default.
        'episode_steps': episode_steps,
        # 13.09.2026 The PPO update-size knobs. Experiment-defining in the strongest sense --
        # they are the run's optimiser, and a sweep over them is only readable if each run says
        # which cell it is. None means "SB3's default", which is what the ~550 runs stored before
        # today used and what they fall back to, so nothing on disk is re-baselined.
        'batch_size': args.batch_size,
        'n_steps': args.n_steps,
        'n_epochs': args.n_epochs,
        'clip_range': args.clip_range,
        'target_kl': args.target_kl,
        'net_arch': args.net_arch,
        # Stability knobs. 'lr' above is the base rate; with a schedule it is the value at step 0.
        'eval_every': args.eval_every,
        'eval_episodes': args.eval_episodes,
        'achieved_goal_in_observation': achieved_goal_in_observation,
        'vision': args.vision,
        'n_sampled_goal': args.n_sampled_goal,
        'cos_goal_pool': args.cos_goal_pool,
        # 02.09.2026 Experiment-defining: the muscle model doubles the action space (2 antagonistic
        # muscles per actuator) and replaces the actuation block of the proprioception observation,
        # so a run trained with it cannot be loaded against a spring-damper env at all. It used to
        # be on the deliberate exclusion list, which was wrong for the same reason 'vision' is on
        # this one.
        'use_muscle': use_muscle,
        # Experiment-defining: SB3 stores the action space in the checkpoint, so a run trained on
        # one range cannot be loaded against the other.
        'muscle_action_space': muscle_action_space,
    }
    with open(f'{save_dir}/data.yml', 'w') as outfile:
        yaml.dump(yaml_data, outfile, default_flow_style=False)

    # Second environment for the periodic evaluation, with the reported protocol baked in:
    # ISR off (it inflates rho_max), goal pinned to the milestone rather than sampled, no
    # curriculum (it would move the goal), and episodes never cut short so every episode gets
    # the same number of chances. Costs another ~3.6 GB RSS, hence opt-in.
    eval_callback = None
    if args.eval_every > 0:
        if env_name != 'roll_over':
            raise ValueError(f"--eval_every is only implemented for roll_over, got "
                             f"--env={env_name}.")
        eval_env = gym.make(env_names[env_name], actuation_model=actuation_model,
            max_episode_steps=episode_steps,
            starting_position=roll_over_starting_position,
            width=480, height=render_height, nopen=nopen,
            isr=False,
            pbrs=pbrs, render_mode='rgb_array',
            touch_params=ROLL_OVER_TOUCH_PARAMS if touch else None,
            achieved_goal_in_observation=achieved_goal_in_observation,
            proprio_params=proprio_params, pbrs_w=pbrs_w, pen_factor=pen_factor,
            pen_metabolic=pen_metabolic,
            goal_function=goal_function,
            gravity_goal_eps=args.gravity_goal_eps,
            gravity_reference_samples=args.gravity_reference_samples,
            goal_tolerance=args.goal_tolerance,
            freeze_leg=freeze_leg, freeze_arm=freeze_arm,
            missing_limb=missing_limb,
            missing_limb_mode=missing_limb_mode,
            ghost_obs=ghost_obs,
            ghost_reference_samples=args.ghost_reference_samples,
            success_at_side_lying=False,
            sparse_reward=sparse_reward,
            # Pin the goal to the full roll. Under --goal_tolerance that value is 1.0, not 0.95:
            # the policy is conditioned on 'desired_goal', so feeding it the number it was never
            # trained on would evaluate an out-of-distribution query.
            goal_low=(1.0 if args.goal_tolerance is not None else 0.95),
            goal_high=(1.0 if args.goal_tolerance is not None else 0.95),
            done_active=False,
            # The floor is part of the task: evaluating a compliant-floor policy on the rigid
            # default would silently measure a different environment than it trained on.
            floor_softness=args.floor_softness,
            floor_friction=args.floor_friction,
            floor_solimp_width=args.floor_solimp_width,
            slope=args.slope,
            init_noise_deg=args.init_noise,
            arms_at_sides=args.arms_at_sides,
            sensory_delay=args.sensory_delay,
            motor_delay=args.motor_delay,
            seatback_angle=args.seatback_angle,
            base_angle=args.base_angle,
            vision_params=DEFAULT_VISION_PARAMS if args.vision else None,
            cos_goal_pool=args.cos_goal_pool,
            muscle_action_space=muscle_action_space,
            age_physio=physio_age, age_morph=morph_age).unwrapped
        eval_callback = RollOverEvalCallback(eval_env=eval_env,
                                             eval_every=args.eval_every,
                                             n_episodes=args.eval_episodes,
                                             save_dir=save_dir,
                                             episode_steps=episode_steps)

    if train_for > 0:
        if model is None:
            raise RuntimeError("Model not defined. Please provide an algorithm name.")
        # 11.10.2026 '--init_seed': hand the seed to the VecEnv, which applies it at its next
        # reset. Every later reset continues that one stream, and the env makes the same draws
        # per reset whatever the episode did, so episode n starts identically across runs.
        if args.init_seed is not None:
            model.get_env().seed(args.init_seed)
        train(model=model,
              save_dir=save_dir,
              train_for=train_for,
              save_every=save_every,
              isr=isr,
              argparse_args=args,
              save_intermediate=save_intermediate,
              eval_callback=eval_callback)
        if eval_callback is not None:
            eval_callback.eval_env.close()

    if should_test:
        # Note here we do not check for 'model is None', because we allow it. If in testing the model is
        # 'None', we just take random actions.
        test(env,
             save_dir,
             model=model,
             render_video=render,
             render_frames=render_frames,
             render_actuations=render_actuations,
             roll_over_starting_position=roll_over_starting_position,
             log_obs=args.log_obs,
             render_video_filename=args.render_video_filename,
             render_fps=args.render_fps,
             seed=args.init_seed)

    env.close()

if __name__ == '__main__':
    main()
