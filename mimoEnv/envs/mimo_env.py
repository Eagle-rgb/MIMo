""" This module defines the base MIMo environment.

The abstract base class is :class:`~mimoEnv.envs.mimo_env.MIMoEnv`. Default parameters for all the sensory modalities
are provided as well.
"""
import os
import numpy as np
import mujoco
from mujoco import MjData, MjModel
import copy
from collections import deque
from typing import Dict, Type

from gymnasium import spaces, utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

from mimoGrowth.spec import grow_spec, strip_textures
from mimoTouch.touch import TrimeshTouch, Touch
from mimoVision.vision import SimpleVision, Vision
from mimoVestibular.vestibular import SimpleVestibular, Vestibular
from mimoProprioception.proprio import SimpleProprioception, Proprioception
from mimoActuation.actuation import ActuationModel, SpringDamperModel
import mimoEnv.utils as mimo_utils
from mimoActuation.actuation_pc1 import SpringDamperModel_PC1
from mimoActuation.actuation_stationary_limbs import SpringDamperModel_Stationary_Limbs

SCENE_DIRECTORY = os.path.abspath(os.path.join(__file__, "..", "..", "assets"))
""" Path to the scene directory.

:meta hide-value:
"""


EMOTES = {
    "default": "tex_head_default",
    "happy": "tex_head_happy",
    "sad": "tex_head_sad",
    "surprised": "tex_head_surprised",
    "angry": "tex_head_angry",
    "disgusted": "tex_head_disgusted",
    "scared": "tex_head_scared",
}
""" Valid facial expressions.

:meta hide-value:
"""


DEFAULT_TOUCH_PARAMS = {
    "scales": {
        "left_toes": 0.010,
        "right_toes": 0.010,
        "left_foot": 0.015,
        "right_foot": 0.015,
        "left_lower_leg": 0.038,
        "right_lower_leg": 0.038,
        "left_upper_leg": 0.027,
        "right_upper_leg": 0.027,
        "hip": 0.025,
        "lower_body": 0.025,
        "upper_body": 0.030,
        "chest": 0.030,
        "head": 0.013,
        "left_eye": 1.0,
        "right_eye": 1.0,
        "left_upper_arm": 0.024,
        "right_upper_arm": 0.024,
        "left_lower_arm": 0.024,
        "right_lower_arm": 0.024,
        "left_hand": 0.007,
        "right_hand": 0.007,
        "left_fingers": 0.002,
        "right_fingers": 0.002,
    },
    "touch_function": "force_vector",
    "response_function": "spread_linear",
}
""" Default touch parameters.

:meta hide-value:
"""


DEFAULT_TOUCH_PARAMS_V2 = {
    "scales": {
        "left_big_toe": 0.010,
        "right_big_toe": 0.010,
        "left_toes": 0.010,
        "right_toes": 0.010,
        "left_foot": 0.015,
        "right_foot": 0.015,
        "left_lower_leg": 0.038,
        "right_lower_leg": 0.038,
        "left_upper_leg": 0.027,
        "right_upper_leg": 0.027,
        "hip": 0.025,
        "lower_body": 0.025,
        "upper_body": 0.030,
        "chest": 0.030,
        "head": 0.013,
        "left_eye": 1.0,
        "right_eye": 1.0,
        "left_upper_arm": 0.024,
        "right_upper_arm": 0.024,
        "left_lower_arm": 0.024,
        "right_lower_arm": 0.024,
        "left_hand": 0.007,
        "right_hand": 0.007,
        "left_ffdistal": 0.002,
        "left_mfdistal": 0.002,
        "left_rfdistal": 0.002,
        "left_lfdistal": 0.002,
        "left_thdistal": 0.002,
        "left_ffmiddle": 0.004,
        "left_mfmiddle": 0.004,
        "left_rfmiddle": 0.004,
        "left_lfmiddle": 0.004,
        "left_thhub": 0.004,
        "left_ffknuckle": 0.004,
        "left_mfknuckle": 0.004,
        "left_rfknuckle": 0.004,
        "left_lfknuckle": 0.004,
        "left_thbase": 0.004,
        "left_lfmetacarpal": 0.007,
        "right_ffdistal": 0.002,
        "right_mfdistal": 0.002,
        "right_rfdistal": 0.002,
        "right_lfdistal": 0.002,
        "right_thdistal": 0.002,
        "right_ffmiddle": 0.004,
        "right_mfmiddle": 0.004,
        "right_rfmiddle": 0.004,
        "right_lfmiddle": 0.004,
        "right_thhub": 0.004,
        "right_ffknuckle": 0.004,
        "right_mfknuckle": 0.004,
        "right_rfknuckle": 0.004,
        "right_lfknuckle": 0.004,
        "right_thbase": 0.004,
        "right_lfmetacarpal": 0.007,
    },
    "touch_function": "force_vector",
    "response_function": "spread_linear",
}
""" Default touch parameters for the v2 version of MIMo with five fingers and two toes.

:meta hide-value:
"""


DEFAULT_VISION_PARAMS = {
    "eye_left": {"width": 256, "height": 256, "fovy":60,
                 "acuity":False, "foveation":False},
    "eye_right": {"width": 256, "height": 256, "fovy":60,
                  "acuity":False, "foveation":False},
}
""" Default vision parameters.

:meta hide-value:
"""


DEFAULT_VESTIBULAR_PARAMS = {
    "sensors": ["vestibular_acc", "vestibular_gyro"],
}
""" Default vestibular parameters.

:meta hide-value:
"""


DEFAULT_PROPRIOCEPTION_PARAMS = {
    "components": ["position", "velocity", "torque", "limits", "actuation"],
    "threshold": .035,
}
""" Default parameters for proprioception. Relative joint positions are always included.

:meta hide-value:
"""


PROPRIOCEPTION_PARAMS_ONLY_QPOS = {
    "components": ["position"],
}
""" Proprioception with only qpos parameters, i.e. only relative joint positions.

:meta hide-value:
"""

DEFAULT_SIZE = 500
""" Default window size for gym rendering functions.

:meta hide-value:
"""


class MIMoEnv(MujocoEnv, utils.EzPickle):
    """ This is the abstract base class for all MIMo experiments.

    This class meets the interface requirements for basic gym classes and adds some additional features. The
    observation space is of dictionary type.

    Sensory modules are configured by a parameter dictionary. Default configuration dictionaries are included in the
    same module as this class, :data:`DEFAULT_PROPRIOCEPTION_PARAMS`, :data:`DEFAULT_TOUCH_PARAMS`
    :data:`DEFAULT_VISION_PARAMS`, :data:`DEFAULT_VESTIBULAR_PARAMS`. Passing these to the constructor will enable the
    relevant sensory module.
    Not passing a dictionary disables the relevant module.
    By default, all sensory modalities are disabled and the only sensor outputs are the relative joint positions.
    Actuation models can also be changed using the `actuation_model` constructor argument. They do not use a
    configuration dictionary, instead deriving all required parameters from the XMLs.

    Implementing subclasses will have to override the following functions:
    - :meth:`.is_success`, to determine when an episode reaches a `success` terminal state.
    - :meth:`.is_failure`, to determine when an episode reaches a `failure` terminal state.
    - :meth:`.is_truncated`, to determine when an episode ends for other reasons, such as a time limit or out of
        bounds condition.
    - :meth:`.compute_reward`, to compute the reward for at each step.
    - :meth:`.reset_model`, which resets the physical simulation. If you wish to randomize some aspect of the scene
      this function is the place to implement that.
    - :meth:`.sample_goal`, which should determine the desired end state.
    - :meth:`.get_achieved_goal`, which should return the achieved end state.

    Depending on the requirements of your experiment any of these functions may be implemented as dummy functions
    returning fixed values.
    Additional functions that may be overridden optionally are:

    - :meth:`._is_done`, which determines the 'terminal' and 'truncated' return values after each step.
    - :meth:`._proprio_setup`, :meth:`._touch_setup`, :meth:`._vision_setup`, :meth:`._vestibular_setup`, these
      functions initialize the associated sensor modality. These should be overridden if you want to replace the default
      implementation. Default implementations are :class:`~mimoProprioception.proprio.SimpleProprioception`,
      :class:`~mimoTouch.touch.DiscreteTouch`, :class:`~mimoVision.vision.SimpleVision`,
      :class:`~mimoVestibular.vestibular.SimpleVestibular`.
    - :meth:`.get_proprio_obs`, :meth:`.get_touch_obs`, :meth:`.get_vision_obs`, :meth:`.get_vestibular_obs`, these
      functions collect the observations of the associated sensor modality. These allow you to do post-processing on
      the output without having to alter the base implementations.
    - :meth:`._step_callback` and :meth:`._substep_callbock`, which are called after every environment and simulation
      step respectively.

    These functions come with default implementations that should handle most scenarios.

    Args:
        model_path (str): The path to the scene xml.
        initial_qpos (Dict[str, float]|None): A dictionary of the initial joint positions. Keys are the joint names,
            with joint positions in radians as values. ``None`` by default.
        frame_skip (int): The number of physics substeps for each simulation step. The duration of each physics step
            is set in the scene XML. Default 2.
        render_mode (str|None): The render mode for gymnasium functions. We support "human", "rgb_array" and
            "depth_array". In mode "human", the environment can be viewed with an interactive viewer. In modes
            "rgb_array" and "depth_array", color images and depths images are rendered and returned. Please see the
            gymnasium documentation for more details.
        camera_id (int): The camera, by ID, which will be used for rendering.
        camera_name (str): The camera, by name, which will be used for rendering.
        width (int): The width of the rendered image.
        height (int): The height of the rendered image.
        age (float|None): The age of MIMo. Can be between 0 and 24 months, and need not be a whole number. If
            ``None`` the original model will be used with no changes. The rescaling happens in an editable
            :class:`mujoco.MjSpec` (see :mod:`mimoGrowth.spec`) rather than in a temporary XML file, so no age writes
            anything to disk and any number of processes may share one read-only scene.
        custom_measurements (dict | None): A dictionary of custom measurements for MIMo.  Keys must match measurement
            names from the ``mimoGrowth/measurements/`` folder, and values are floats representing measurements in centimeters.
        strip_textures (bool): Replace MIMo's textures with 1x1 flat ones before compiling. The compiled physics is
            bit-identical and the model loses 1.02 GB of texture data, which is 99.99 % of it -- one env costs 1.8 GB
            instead of 3.7, and an embodiment swap 26 ms instead of 937. **Only for runs that render nothing**: MIMo
            comes out in flat colours, and a vision observation would be those flat colours with no error to notice.
            Default ``False``, so nothing changes for code that does not ask. See
            :func:`mimoGrowth.spec.strip_textures`.
        proprio_params (Dict|None): The configuration dictionary for the proprioceptive system. If ``None`` the module
            is disabled. Default ``None``.
        touch_params (Dict|None): The configuration dictionary for the touch system. If ``None`` the module is disabled.
            Default ``None``.
        vision_params (Dict|None): The configuration dictionary for the vision system. If ``None`` the module is
            disabled. Default ``None``.
        vestibular_params (Dict|None): The configuration dictionary for the vestibular system. If ``None`` the module is
            disabled. Default ``None``.
        actuation_model (Type[ActuationModel]): Class for the actuation model. Default is
            :class:`~mimoActuation.actuation.SpringDamperModel`. Note that this must be a class, not an instance.
        goals_in_observation (bool): If ``True`` the desired and achieved goals are included in the observation
            dictionary. Default ``True``.
        done_active (bool): If ``True``, :meth:`._is_done` returns ``True`` if the simulation reaches a success or
            failure state. If ``False``, :meth:`._is_done` always returns ``False`` and the function calling
            :meth:`.step` has to figure out when to stop or reset the simulation on its own.

    Attributes:
        model (MjModel): The MuJoCo model object.
        data (MjData): The MuJoCo data object.
        init_qpos (np.ndarray): The initial position vector for the entire scene. Can be used with :meth:`.set_state`
            to return the simulation to its initial state.
        init_qvel (np.ndarray): The initial velocity vectors for the whole scene. Can be used with :meth:`.set_state`
            to return the simulation to its initial state.
        frame_skip: The number of simulation substeps for each environment step.
        age (float|None): The age of MIMo.
        goal (object): The desired goal.
        action_space (gym.spaces.Space): The action space. See Gym documentation for more.
        observation_space (gym.spaces.Space): The observation space. See Gym documentation for more.
        actuation_model (ActuationModel): Reference to the actuation model instance.
        proprio_params (Dict): The configuration dictionary for the proprioceptive system.
        touch_params (Dict): The configuration dictionary for the touch system.
        vision_params (Dict): The configuration dictionary for the vision system.
        vestibular_params (Dict): The configuration dictionary for the vestibular system.
        proprioception (Proprioception): A reference to the proprioception instance.
        touch (Touch): A reference to the touch instance.
        vision (Vision): A reference to the vision instance.
        vestibular (Vestibular): A reference to the vestibular instance.
        facial_expressions (Dict[str, int]): A dictionary linking emotions with their associated facial textures. The
            keys of this dictionary are valid inputs for :meth:`.swap_facial_expression`.
        goals_in_observation (bool): If ``True`` the desired goal are included in the observation
            dictionary. Default ``True``. This was changed: Previously, we had 'achieved_goal' in the observation as
            well, but we removed it and instead introduced parameter 'achieved_goal_in_observation'.
        achieved_goal_in_observation (bool): If ``True`` and 'goals_in_observation' is ``True``, augments observation
            with 'achieved_goal' instead of only 'desired_goal'.
        done_active (bool): If ``True``, :meth:`._is_done` returns ``True`` if the simulation reaches a success or
            failure state. If ``False``, :meth:`._is_done` always returns ``False` and the function calling
            :meth:`.step` has to figure out when to stop or reset the simulation on its own.
        camera_id (int): The camera, by ID, which will be used to render images.
        camera_name (str): The camera, by name, which will be used to render images.
        render_mode (str): The render mode for basic calls to :meth:`.render`.
    """

    def __init__(self,
                 model_path,
                 initial_qpos=None,
                 frame_skip=2,
                 sensory_delay=0,
                 motor_delay=0,
                 render_mode=None,
                 camera_id=None,
                 camera_name=None,
                 width=DEFAULT_SIZE,
                 height=DEFAULT_SIZE,
                 default_camera_config=None,
                 age=18,
                 custom_measurements=None,
                 strip_textures=False,
                 proprio_params=None,
                 touch_params=None,
                 vision_params=None,
                 vestibular_params=None,
                 actuation_model=SpringDamperModel,
                 goals_in_observation=True,
                 achieved_goal_in_observation=False,
                 pca=None,
                 done_active=False,
                 freeze_leg=False,
                 freeze_arm=False):
        utils.EzPickle.__init__(**locals())

        # self.fullpath = os.path.abspath(model_path)
        self.frame_skip = frame_skip

        self.age = age
        self.proprio_params = proprio_params
        self.touch_params = touch_params
        self.vision_params = vision_params
        self.vestibular_params = vestibular_params

        self.proprioception = None
        self.touch = None
        self.vision = None
        self.vestibular = None

        self.goals_in_observation = goals_in_observation
        self.achieved_goal_in_observation = achieved_goal_in_observation
        self.done_active = done_active
        # 17.10.2026 Delays in env steps (one step = frame_skip physics steps, 10 ms for the
        # roll-over env). 'delay=d' means the policy sees the observation from d steps ago and
        # the action it sends now is applied d steps later. See '_delayed_observation'.
        for name, value in (("sensory_delay", sensory_delay), ("motor_delay", motor_delay)):
            if int(value) != value or value < 0:
                raise ValueError(f"'{name}' must be a non-negative integer, got {value}.")
        self.sensory_delay = int(sensory_delay)
        self.motor_delay = int(motor_delay)

        # Here we have most MIMo specific attributes. These are populated during _initialize_simulation, which is
        # called by MujocoEnv during its initialization.
        # MIMo components
        self.mimo_joints = None
        self.mimo_actuators = None
        # Face emotions:
        self.facial_expressions = None
        self._head_material_id = None
        self.observation_normalization_mean = None
        self.observation_normalization_std = None

        # Currently a type, will be replaced with an instance during _initialize_simulation
        self.actuation_model = actuation_model
        self.freeze_leg = freeze_leg
        self.freeze_arm = freeze_arm
        self.pca = pca

        self._initial_qpos = initial_qpos
        self.custom_measurements = custom_measurements
        self.strip_textures = strip_textures

        # 02.09.2026 The growth used to write '<scene>_temp.xml' next to the original and delete
        # it after loading. On the cluster all 18 machines share one home, so they raced on that
        # one filename and every machine but the first died -- and 'create_growth_scene' could
        # not handle the roll-over scenes at all, which is why the age scenes ended up
        # pre-generated. Growth now happens in an 'MjSpec' instead: nothing is written, the asset
        # tree may be read-only, and the age is no longer restricted to whichever files exist.
        # 'model_path' therefore stays the unmodified base scene, which is all gymnasium's
        # 'MujocoEnv.__init__' wants it for; ':meth:`._initialize_simulation`' compiles the spec.
        self.model_path = model_path
        self.model_spec = self._build_model_spec()

        # Load XML and initialize everything
        super().__init__(self.model_path,
                         frame_skip,
                         observation_space=None,
                         render_mode=render_mode,
                         width=width,
                         height=height,
                         camera_id=camera_id,
                         camera_name=camera_name,
                         default_camera_config=default_camera_config)

        self.initialize()

    def _build_model_spec(self):
        """ The editable :class:`mujoco.MjSpec` this environment compiles its model from.

        Returns ``None`` when the scene is to be loaded exactly as it sits on disk, which is the
        case whenever :attr:`.age` is ``None`` -- every upstream environment, and the roll-over
        environment before the growth was made continuous.

        Override this to modify the model before it is compiled: amputations, a different age per
        body region, anything that has to exist before ``mj_compile`` rather than being patched
        onto the finished model afterwards. It is called once from the constructor and again from
        anything that swaps the embodiment, so it must derive everything from ``self`` and must
        not assume the simulation exists yet.

        Returns:
            mujoco.MjSpec|None: The spec to compile, or ``None`` to load :attr:`.model_path`.
        """
        if self.age is None and not self.strip_textures:
            return None
        spec = (grow_spec(self.model_path, self.age, custom=self.custom_measurements)
                if self.age is not None else mujoco.MjSpec.from_file(self.model_path))
        return self._finish_model_spec(spec)

    def _finish_model_spec(self, spec):
        """ Apply the settings that are independent of what the subclass put in the spec.

        Call this at the end of every ':meth:`._build_model_spec`' override. Currently that is
        only the texture strip, which is a property of the *run* (is anything going to look at
        this model?) rather than of the body the subclass built.

        Arguments:
            spec (mujoco.MjSpec): The spec the override produced.

        Returns:
            mujoco.MjSpec: The same spec.
        """
        if self.strip_textures:
            strip_textures(spec)
        return spec

    def compile_model(self):
        """ Compile the current :attr:`.model_spec`, or load :attr:`.model_path` if there is none.

        Returns:
            mujoco.MjModel: The compiled model.
        """
        if self.model_spec is None:
            return mujoco.MjModel.from_xml_path(self.model_path)
        return self.model_spec.compile()

    def initialize(self):
        """ Called upon construction and when hot-swapping embodiments. """
        self.actuation_model.initialize()
        self._env_setup()
        self._set_observation_space()
        self.goal = self.sample_goal()
        self.observations = []
        
    def _initialize_simulation(self,):
        super()._initialize_simulation()

        from importlib.metadata import version
        GYMNASIUM_MAJOR_VERSION = int(version('gymnasium')[0])
        print(f"Using gymnasium major version {GYMNASIUM_MAJOR_VERSION}.")

        # In gymnasium version 1.3.0, we must initialize model and data like this and
        # _initialize_simulation expects us to return them as a tuple. I perform
        # this check by just checking for major version >= 1
        #if GYMNASIUM_MAJOR_VERSION > 0:
        self.model = self.compile_model()
        self.data = mujoco.MjData(self.model)

        fps = int(np.round(1 / self.dt))
        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
                "depth_array",
            ],
            "render_fps": fps,
        }

        self._get_joints()
        self._get_actuators()

        self._get_facial_expressions(EMOTES)

        # Set qpos:
        self._set_initial_position(self._initial_qpos)

        if self.freeze_leg or self.freeze_arm and self.actuation_model == SpringDamperModel:
            self.actuation_model = SpringDamperModel_Stationary_Limbs(self, self.mimo_actuators, self.freeze_arm, self.freeze_leg)
        elif self.actuation_model == SpringDamperModel_PC1:
            self.actuation_model = SpringDamperModel_PC1(self, self.mimo_actuators, self.pca)
        else:
            self.actuation_model = self.actuation_model(self, self.mimo_actuators)

        # if GYMNASIUM_MAJOR_VERSION > 0:
        return self.model, self.data

    @property
    def n_actuators(self):
        """ The number of actuators for MIMo.

        Returns:
            int: The number of actuators for MIMo.
        """
        return self.mimo_actuators.shape[0]

    def _get_actuators(self):
        """ Saves IDs of the actuators associated with MIMo in :attr:`.mimo_actuators`.
        """
        actuators = []
        for i in range(self.model.nu):
            actuator_name = self.model.actuator(i).name
            if actuator_name.startswith("act:"):
                actuators.append(i)
        self.mimo_actuators = np.asarray(actuators)

    def _get_joints(self):
        """ Saves the IDs of the joints associated with MIMO in :attr:`.mimo_joints`.
        """
        joints = []
        for i in range(self.model.njnt):
            joint_name = self.model.joint(i).name
            if joint_name.startswith("robot:"):
                joints.append(i)
        self.mimo_joints = np.asarray(joints)

    def _set_action_space(self):
        """ Sets the action space attribute.

        By default, the actuation space contains only MIMos actuators.
        """

        # If motor delays, creates the action history
        if self.motor_delay > 0:
            self._reset_action_history()

        self.action_space = self.actuation_model.get_action_space()

    def _set_observation_space(self):
        """ Sets the observation space attribute.

        Calls the getter functions for each obs, i.e. 'get_proprio_obs()' and sets
        the gymnasium spaces shape using that observation shape. Avoids calling '_get_obs()',
        because there we already want to get a 'desired_goal', but this may only be available after
        we know the observation space shape. For example, in GCRL, the 'desired_goal' might
        be of shape the same as the observation and thus needs to know the space of the
        observation. This is a classical 'Henne und Ei' problem.
        """
        # Observation spaces
        if self.proprio_params is not None:
            obs = self.get_proprio_obs()
            print(f"Proprioception shape: {obs.shape}.")
            spaces_dict = {
                "observation": spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float64)
            }
        else: spaces_dict = { }
        if self.touch:
            obs = self.get_touch_obs().ravel()
            print(f"Using touch. Touch shape: {obs.shape}.")
            spaces_dict["touch"] = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float32)
        if self.vision:
            obs = self.get_vision_obs()
            for sensor in self.vision_params:
                spaces_dict[sensor] = spaces.Box(0, 255, shape=obs[sensor].shape, dtype=np.uint8)
        if self.vestibular:
            obs = self.get_vestibular_obs()
            print(f"Using vestibular. Vestibular shape: {obs.shape}.")
            spaces_dict["vestibular"] = spaces.Box(-np.inf, np.inf, shape=obs.shape, dtype=np.float64)
        if self.goals_in_observation:
            goal_space = self.get_goal_space(spaces_dict)
            spaces_dict["desired_goal"] = goal_space
            if self.achieved_goal_in_observation:
                spaces_dict["achieved_goal"] = goal_space

        # If sensory delays, creates empty observation history
        if self.sensory_delay > 0:
            self._reset_obs_history()

        self.observation_space = spaces.Dict(spaces_dict)

    def _get_facial_expressions(self, emotion_textures):
        """ Associates facial textures in the model with human-readable names for the associated emotions.

        Args:
            emotion_textures (Dict[str, str]): A dictionary with names for emotions as keys and the XML names of the
                associated facial textures as values.
        """
        self.facial_expressions = {}
        for emote in emotion_textures:
            tex_name = emotion_textures[emote]
            tex_id = self.model.texture(tex_name).id
            self.facial_expressions[emote] = tex_id
        head_material_name = "head"
        self._head_material_id = self.model.material(head_material_name).id

    def _env_setup(self):
        """ This function initializes all the sensory components of the model.

        Calls the setup functions for all the sensory components.
        """
        # Our init goes here. At this stage the mujoco model is already loaded, but some of the gym attributes, such as
        # observation space and goals are not set yet

        # Do setups
        self.proprio_setup(self.proprio_params)
        if self.touch_params is not None:
            self.touch_setup(self.touch_params)
        if self.vision_params is not None:
            self.vision_setup(self.vision_params)
        if self.vestibular_params is not None:
            self.vestibular_setup(self.vestibular_params)
        # Should be able to get all types of sensor outputs here

    def _set_initial_position(self, initial_qpos):
        """ Sets the initial positions for joints in the environment.

        The input should be a dictionary with joint names as keys and joint positions (in radians as floats) as values.
        Thin function then sets each listed joint to the corresponding position. Joints not contained in the dictionary
        are left unaltered.

        Args:
            initial_qpos (dict[str, float]): A dictionary with joint names as keys and joint positions (in radians as
                floats) as values.
        """
        if initial_qpos:
            for joint_name in initial_qpos:
                mimo_utils.set_joint_qpos(self.model, self.data, joint_name, initial_qpos[joint_name])

    def proprio_setup(self, proprio_params):
        """ Perform the setup and initialization of the proprioceptive system.

        This should be overridden if you want to use another implementation!

        Args:
            proprio_params (dict): The parameter dictionary.
        """
        self.proprioception = SimpleProprioception(self, proprio_params)

    def touch_setup(self, touch_params):
        """ Perform the setup and initialization of the touch system.

        This should be overridden if you want to use another implementation!

        Args:
            touch_params (dict): The parameter dictionary.
        """
        self.touch = TrimeshTouch(self, touch_params)

    def vision_setup(self, vision_params):
        """ Perform the setup and initialization of the vision system.

        This should be overridden if you want to use another implementation!

        Args:
            vision_params (dict): The parameter dictionary.
        """
        for eye in vision_params:
            # If acuity is True but not specified, use age-based acuity
            if (vision_params[eye]["acuity"] is True) and (type(vision_params[eye]["acuity"])==bool):
                vision_params[eye]["acuity"] = self.age
            # If foveation is True but not specified, use default strength (lambda=10)
            if (vision_params[eye]["foveation"] is True) and (type(vision_params[eye]["foveation"])==bool):
                vision_params[eye]["foveation"] = 10.0
        self.vision = SimpleVision(self, vision_params)

    def vestibular_setup(self, vestibular_params):
        """ Perform the setup and initialization of the vestibular system.

        This should be overridden if you want to use another implementation!

        Args:
            vestibular_params (dict): The parameter dictionary.
        """
        self.vestibular = SimpleVestibular(self, vestibular_params)

    def _single_mujoco_step(self):
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_rnePostConstraint(self.model, self.data)

    def _set_action(self, action):
        """ Set the action for the next step.

        Calls the actuation models function :meth:`mimoActuation.actuation.ActuationModel.action`. What exactly happens
        depends on the specific implementation.

        Args:
            action (numpy.ndarray): A numpy array with control values.
        """
        # If motor delays, return delayed action
        if self.motor_delay > 0:
            action = self._delayed_action(action)
        self.actuation_model.action(action)

    def _delayed_action(self, action):
        """ Stores current action and returns a past one.

        Args:
            action (numpy.ndarray): A numpy array with control values.

        Returns:
            numpy.ndarray: Action array from self.motor_delay timesteps in the past.
        """
        # 17.10.2026 Rewritten. The old version appended and then popped from a list, which made
        # 'motor_delay=d' a delay of d-1 steps (1 was a no-op; measured bit-identical to no delay),
        # and the list was only ever cleared in '_reset_simulation', which gymnasium 1.0.0 never
        # calls -- so the first actions of an episode were the previous episode's last ones.
        # Now: a deque of length d+1, pre-filled with d neutral actions at every reset, so action
        # a_t is applied at step t+d and the first d steps of an episode are neutral.
        self._action_history.append(np.array(action, copy=True))
        return self._action_history[0]

    def _reset_action_history(self):
        """ Empties the motor delay buffer: the next :attr:`.motor_delay` steps apply the neutral action. """
        neutral = self.actuation_model.neutral_action()
        self._action_history = deque([neutral] * self.motor_delay, maxlen=self.motor_delay + 1)

    def _reset_obs_history(self):
        """ Empties the sensory delay buffer: the next observations repeat the reset observation. """
        self._obs_history = deque(maxlen=self.sensory_delay + 1)

    def reset(self, *, seed=None, options=None):
        """ Clears the sensorimotor delay buffers, then resets as :class:`MujocoEnv` does.

        17.10.2026 The buffers used to be cleared in '_reset_simulation', which gymnasium 1.0.0's
        'MujocoEnv.reset' does not call. Cleared before 'reset_model', because that is where the
        reset observation is collected and has to enter an empty buffer.
        """
        if self.sensory_delay > 0:
            self._reset_obs_history()
        if self.motor_delay > 0:
            self._reset_action_history()
        return super().reset(seed=seed, options=options)

    def do_simulation(self, action, n_frames):
        """ Step simulation forward for `n_frames` number of steps.

        Args:
            action (np.ndarray): The control input for the actuators.
            n_frames (int): The number of physics steps to perform.
        """
        self._set_action(action)
        for _ in range(n_frames):
            self.actuation_model.substep_update()
            self._single_mujoco_step()
            self._substep_callback()

    def step(self, action):
        """ Run one timestep of the environment's dynamics.

        This function takes a simulation step with the given control inputs, collects the observations, computes the
        reward and finally determines if we are done with this episode or not. :meth:`._get_obs` collects the
        observations, :meth:`.compute_reward` calculates the reward.`:meth:`._is_done` is called to determine if we
        have reached a terminal state and :meth:`._step_callback` can be used for extra functions each step, such as
        incrementing a step counter. Both the 'terminated' and 'truncated' return values are determined by
        `:meth:`._is_done`.

        Args:
            action (np.ndarray): An action provided by the agent

        Returns:
            observation (object): this will be an element of the environment's :attr:`observation_space`.
                This may, for instance, be a numpy array containing the positions and velocities of certain objects.
            reward (float): The amount of reward returned as a result of taking the action.
            terminated (bool): whether a `terminal state` (success or failure as defined under the MDP of the task) is
                reached. In this case further step() calls could return undefined results.
            truncated (bool): whether a truncation condition outside the scope of the MDP is satisfied.
                Typically a timelimit, but could also be used to indicate agent physically going out of bounds.
                Can be used to end the episode prematurely before a `terminal state` is reached.
            info (dictionary): `info` contains auxiliary diagnostic information (helpful for debugging, learning, and
                logging).
                This might, for instance, contain: metrics that describe the agent's performance state, variables that
                are hidden from observations, or individual reward terms that are combined to produce the total reward.
        """
        self.do_simulation(action, self.frame_skip)
        self._step_callback()
        obs = self._get_obs()
        self._obs_callback()

        achieved_goal = self.get_achieved_goal()

        # Done always false if not done_active, else either of is_success or is_failure must be true
        is_success = self.is_success(achieved_goal, self.goal)
        is_failure = self.is_failure(achieved_goal, self.goal)

        info = {
            "is_success": is_success,
            "is_failure": is_failure,
        }

        if not self.goals_in_observation:
            # info["achieved_goal"] = copy.deepcopy(achieved_goal)
            info["desired_goal"] = copy.deepcopy(self.goal)

        if not self.goals_in_observation or not self.achieved_goal_in_observation:
            info['achieved_goal'] = copy.deepcopy(achieved_goal)

        terminated, truncated = self._is_done(achieved_goal, self.goal, info)
        reward = self.compute_reward(achieved_goal, self.goal, info)

        return obs, reward, terminated, truncated, info

    def _step_callback(self):
        """ A custom callback that is called after stepping the simulation, but before collecting observations.

        Useful to enforce additional constraints on the simulation state before observations are collected.
        Note that the sensory modalities do not update until get_obs is called, so they will not have updated to the
        current timestep.
        """

    def _substep_callback(self):
        """ A custom callback that is called after each simulation substep.
        """

    def _obs_callback(self):
        """ A custom callback that is called after collecting the observations.

        Like _step_callback, but with up-to-date observations.
        """

    def _reset_simulation(self):
        """ Resets MuJoCo and actuation simulation data and samples a new goal."""
        super()._reset_simulation()
        self.actuation_model.reset()
        self.goal = self.sample_goal()
        # Gym mujoco renderer breaks when MjModel and MjData are reset, so re-initialize here.
        default_camera_config = self.mujoco_renderer.default_cam_config
        self.mujoco_renderer.close()
        self.mujoco_renderer = MujocoRenderer(
            self.model, self.data, default_camera_config
        )
        # If sensorimotor delays, reset histories. (Dead under gymnasium 1.0.0 like the rest of
        # this method; 'reset' does it now.)
        if self.sensory_delay > 0:
            self._reset_obs_history()
        if self.motor_delay > 0:
            self._reset_action_history()

    def get_proprio_obs(self, sparse=False):
        """ Collects and returns the outputs of the proprioceptive system.

        Override this function if you want to make some simple post-processing!

        Parmeters:
            sparse (bool): Return only relative joint qpos as proprioception observation.

        Returns:
            numpy.ndarray: A numpy array containing the proprioceptive output.
        """
        if sparse:
            return self.proprioception.get_sparse_proprioception_obs()
        return self.proprioception.get_proprioception_obs()

    def get_touch_obs(self):
        """ Collects and returns the outputs of the touch system.

        Override this function if you want to make some simple post-processing!

        Returns:
            numpy.ndarray: A numpy array containing the touch output.
        """
        touch_obs = self.touch.get_touch_obs()
        return touch_obs

    def get_vision_obs(self):
        """ Collects and returns the outputs of the vision system.

        Override this function if you want to make some simple post-processing!

        Returns:
            dict[str, np.ndarray]: A dictionary with one entry for each separate image. In the default implementation
            each eye renders one image, so each eye gets one entry.
        """
        vision_obs = self.vision.get_vision_obs()
        return vision_obs

    def get_vestibular_obs(self):
        """ Collects and returns the outputs of the vestibular system.

        Override this function if you want to make some simple post-processing!

        Returns:
            numpy.ndarray: A numpy array with the vestibular data.
        """
        vestibular_obs = self.vestibular.get_vestibular_obs()
        return vestibular_obs
    
    def get_desired_goal_obs(self):
        """ Returns the desired goal observation. """
        raise NotImplementedError

    def _get_obs(self, without_goals=False, sparse_proprio=False):
        """Returns the observation.

        This function should return all simulation outputs relevant to whatever learning algorithm you wish to use. We
        always return proprioceptive information in the 'observation' entry, and this information always includes
        relative joint positions. Other sensory modalities get their own entries, if they are enabled. If
        :attr:`.goals_in_observation` is set to ``True``, the achieved and desired goal are also included.

        Parameters:
            without_goal (bool): Specify to 'True' if you want to leave out goals in observation even if
                'self.goals_in_observation' is set.

        Returns:
            Dict: A dictionary containing simulation outputs with separate entries for each sensor modality.
        """
        # robot proprioception:
        if self.proprio_params:
            proprio_obs = self.get_proprio_obs(sparse_proprio)
            observation_dict = {
                "observation": proprio_obs,
            }
        else:
            observation_dict = { }
        # robot touch sensors:
        if self.touch:
            touch_obs = self.get_touch_obs().ravel()
            observation_dict["touch"] = touch_obs
        # robot vision:
        if self.vision:
            vision_obs = self.get_vision_obs()
            for sensor in vision_obs:
                observation_dict[sensor] = vision_obs[sensor]
        # vestibular
        if self.vestibular:
            vestibular_obs = self.get_vestibular_obs()
            observation_dict["vestibular"] = vestibular_obs

        # Apply observation normalization.
        if self.observation_normalization_mean is not None:
            keys = observation_dict.keys()

            for key in keys:
                if key not in self.observation_normalization_mean:
                    continue

                observation_dict[key] = (observation_dict[key] - self.observation_normalization_mean[key]) / self.observation_normalization_std[key]

        if not without_goals and self.goals_in_observation:
            if self.achieved_goal_in_observation:
                achieved_goal = self.get_achieved_goal()
                observation_dict["achieved_goal"] = achieved_goal
            observation_dict["desired_goal"] = self.get_desired_goal_obs()

        if self.sensory_delay == 0:
            return observation_dict
        else:
            # If sensory delays, return delayed observations
            return self._delayed_observation(observation_dict)

    def _delayed_observation(self, observation):
        """ Stores current observation and returns a past one.

        Args:
            observation (dict): Current observation dictionary for all active modalities.

        Returns:
            Dict: Observation dictionary from self.delay timesteps in the past.
        """
        # 17.10.2026 Rewritten, same two bugs as '_delayed_action': 'sensory_delay=d' delayed by
        # d-1 steps, and the buffer survived the reset, so the reset observation of episode n+1
        # was a step of episode n. Now a deque of length d+1, emptied in 'reset': the reset
        # observation o_0 is returned for steps 0..d, then o_{t-d}.
        #
        # 'desired_goal' is NOT delayed. It is the task MIMo is given, not something he senses,
        # and a delayed copy would hand him the previous episode's goal for the first d steps under
        # --goal_low/--goal_high. 'achieved_goal' IS delayed: it stands for MIMo's own estimate of
        # his posture, and he can only know that through his (delayed) senses.
        #
        # Copies, because a sensor getter returning a view of a buffer it overwrites would
        # otherwise make every entry in the history the current one.
        sensed = {key: np.array(value, copy=True) for key, value in observation.items()
                  if key != "desired_goal"}
        self._obs_history.append(sensed)
        delayed = dict(self._obs_history[0])
        if "desired_goal" in observation:
            delayed["desired_goal"] = observation["desired_goal"]
        return delayed

    def swap_facial_expression(self, emotion):
        """ Changes MIMos facial texture.

        Valid emotion names are in :attr:`.facial_expression`, which links readable emotion names to their associated
        texture ids.

        Args:
            emotion (str): A valid emotion name.
        """
        assert emotion in self.facial_expressions, f"{emotion} is not a valid facial expression!"
        new_tex_id = self.facial_expressions[emotion]
        self.model.mat_texid[self._head_material_id] = new_tex_id

    def _is_done(self, achieved_goal, desired_goal, info):
        """ This function should determine if we reached the end of an episode. Dummy implementation.

        By default, this function always returns ``False``. If :attr:`.done_active` is set to ``True``, instead returns
        ``True`` if either :meth:`.is_success` or :meth:`.is_failure` return ``True``.
        The goal parameters are there to allow this class to be more easily overridden by subclasses, should this be
        required. They are ignored by default.

        Args:
            achieved_goal (object): The goal that was achieved during execution.
            desired_goal (object): The desired goal that we asked the agent to attempt to achieve.
            info (dict): An info dictionary with additional information.

        Return:
            terminated (bool): Whether the current episode reached a success or failure state.
            truncated (bool): Whether the current episode entered some kind of invalid condition or "finished" due to
                some other constraint, such as a time limit.
        """
        done = self.done_active and (info["is_success"] or info["is_failure"])
        truncated = self.is_truncated()
        return done, truncated

    def is_success(self, achieved_goal, desired_goal):
        """ Indicates if the achieved goal matches the desired goal.

        Args:
            achieved_goal (object): The goal that was achieved during execution.
            desired_goal (object): The desired goal that we asked the agent to attempt to achieve.

        Returns:
            bool: If we successfully reached the desired goal state.
        """
        raise NotImplementedError

    def is_failure(self, achieved_goal, desired_goal):
        """Indicates that we reached a failure state.

        Args:
            achieved_goal (object): The goal that was achieved during execution.
            desired_goal (object): The desired goal that we asked the agent to attempt to achieve.

        Returns:
            bool: If we reached an unrecoverable failure state.
        """
        raise NotImplementedError

    def is_truncated(self):
        """ Indicates that we reached an ending condition other than a success or failure state, such as a time limit.

        Returns:
            bool: If we reached some ending condition other than a terminal state.
        """
        raise NotImplementedError

    def reset_model(self):
        """ This function should reset the simulation state and return observations for the post-reset state.

        Returns:
            Dict: The observations after reset.
        """
        raise NotImplementedError
        
    def get_goal_space(self, spaces_dict):
        """ Should return the goal space. """
        raise NotImplementedError

    def sample_goal(self):
        """ Should sample a new goal and return it.

        Returns:
            object: The desired end state.
        """
        raise NotImplementedError

    def get_achieved_goal(self):
        """ Should return the goal that was achieved during the simulation.

        Returns:
            object: The achieved end state.
        """
        raise NotImplementedError

    def compute_reward(self, achieved_goal, desired_goal, info):
        """Compute the step reward.

        This externalizes the reward function and makes it dependent on a desired goal and the one that was achieved.
        If you wish to include additional rewards that are independent of the goal, you can include the necessary values
        to derive it in `info` and compute it accordingly.

        Args:
            achieved_goal (object): the goal that was achieved during execution
            desired_goal (object): the desired goal that we asked the agent to attempt to achieve
            info (dict): an info dictionary with additional information

        Returns:
            float: The reward that corresponds to the provided achieved goal w.r.t. to the desired
            goal. Note that the following should always hold true:
                - ob, reward, done, info = env.step()
                - assert reward == env.compute_reward(ob['achieved_goal'], ob['desired_goal'], info)
        """
        raise NotImplementedError
