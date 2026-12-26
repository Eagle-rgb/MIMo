""" Acceptance checks that the environment builds the embodiment it claims to.

Run this after touching the age, the amputation or the curriculum path::

    for t in $(python mimoEnv/embodiment_check.py --list); do
        MUJOCO_GL=osmesa python mimoEnv/embodiment_check.py $t
    done

08.09.2026 The environment used to select one of 96 pre-generated scene files -- 16 age pairs and
5 amputations of each. It now grows :data:`~mimoEnv.envs.roll_over.BASE_SCENE` in an editable
``MjSpec`` (:mod:`mimoGrowth.spec`), which is what makes fractional ages and a 30-stage
curriculum possible and what stops 18 cluster machines racing on one temporary filename.

``mimoGrowth/spec_check.py`` proves the growth itself reproduces those files. This file proves
the *environment* does: that the model reaching MuJoCo after ``__init__`` and after every
``set_embodiment`` is the one the corresponding stored scene compiles to. The two are not the
same claim -- the environment also patches the compiled model (the floor, the ghost limb) and
re-runs ``initialize()``, and it is the environment that stored policies were trained against.

**Memory: one env is ~3.6 GB and this holds a reference model beside it.** Run the sections one
per process, as above.

Two fields need a statement rather than a zero tolerance, and both were found by writing the
zero-tolerance version first:

* ``actuator_user`` holds FMAX, which the pre-generated ``act_<n>_mo.xml`` files write with
  ``%.6g``. The reference itself carries six digits, so this is compared relatively against
  :data:`FMAX_TOLERANCE`. It shows up only when the physiological age differs from the base
  scene's, which is exactly when FMAX is rescaled.
* the ghost limb is a deliberate runtime patch that zeroes the gear of the limb's actuators, so
  a ghost model is *supposed* to differ from the intact scene. Checked against what the patch
  claims to do rather than against the file.
"""
import argparse
import gc
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np

import gymnasium as gym
import mujoco

import mimoEnv  # noqa: F401  (registers MIMoRollOver-v0)
from mimoEnv.envs.mimo_env import SCENE_DIRECTORY

PRONE = os.path.join(SCENE_DIRECTORY, "roll_over", "prone")

FIELDS = ("geom_size", "geom_pos", "geom_quat", "geom_type", "body_pos", "body_mass",
          "body_inertia", "body_ipos", "jnt_pos", "jnt_range", "actuator_gear",
          "dof_damping", "jnt_stiffness")

HAND_TYPED_SITES = {"KOBAYASHI_Torso", "KOBAYASHI_RWrist", "KOBAYASHI_LWrist",
                    "KOBAYASHI_RAnkle", "KOBAYASHI_LAnkle"}
""" Marker sites the stored scenes carry as hand-typed numbers and the schema now derives.

Sub-millimetre, analysis-only. See ``mimoGrowth/spec_check.py:test_kobayashi_sites``, which
measures the gap; here they are simply held out so it cannot mask a real drift.
"""

FMAX_TOLERANCE = 1e-5
""" Relative, and it is the stored files' own ``%.6g`` precision rather than slack. """

TEXTURE_BUDGET = 10_000
""" Bytes of ``tex_data`` a stripped model may still hold.

The strip replaces each texture with a 1x1 one rather than deleting it, so the ``<material>``
elements that name them still resolve. Thirteen textures come to 219 bytes against 1.02 GB
unstripped, so this bound is three orders of magnitude clear of both.
"""

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


def make_env(**kwargs):
    params = dict(starting_position='supine', touch_params=None, isr=False,
                  age_physio=9, age_morph=9, achieved_goal_in_observation=True)
    params.update(kwargs)
    return gym.make('MIMoRollOver-v0', **params).unwrapped


def snapshot(model):
    """ Copy the compared arrays out of a model so the model itself can be freed.

    Sections that hold two envs at once would otherwise peak at ~7.4 GB.

    Arguments:
        model (mujoco.MjModel): The model to read.

    Returns:
        dict[str, numpy.ndarray]: One copied array per entry of :data:`FIELDS`.
    """
    return {field: np.array(getattr(model, field), copy=True) for field in FIELDS}


def compare_to_scene(model, scene, label):
    """ Assert a live env model equals what a stored scene compiles to. """
    reference = mujoco.MjModel.from_xml_path(os.path.join(PRONE, scene))

    worst, where = 0.0, "-"
    for field in FIELDS:
        a, b = getattr(reference, field), getattr(model, field)
        if a.shape != b.shape:
            worst, where = float("inf"), f"{field} shape {a.shape} vs {b.shape}"
            break
        difference = float(np.max(np.abs(a - b))) if a.size else 0.0
        if difference > worst:
            worst, where = difference, field

    keep = [i for i in range(reference.nsite)
            if reference.site(i).name not in HAND_TYPED_SITES]
    sites = float(np.max(np.abs(reference.site_pos[keep] - model.site_pos[keep])))

    driven = np.abs(reference.actuator_user) > 0
    fmax = float(np.max(np.abs(reference.actuator_user[driven] - model.actuator_user[driven])
                        / np.abs(reference.actuator_user[driven]))) if driven.any() else 0.0

    sizes = (reference.nq, reference.nu, reference.nsensor)
    live = (model.nq, model.nu, model.nsensor)

    check(f"{label:36s}", worst == 0.0 and sites == 0.0 and sizes == live
          and fmax < FMAX_TOLERANCE,
          f"fields {worst:.3e} ({where}), sites {sites:.3e}, FMAX {fmax:.2e} rel, "
          f"nq/nu/nsensor {live}" + ("" if sizes == live else f" != {sizes}"))
    del reference
    gc.collect()


def test_construction_matches_stored_scenes():
    """ The env built at an age pair is the scene that age pair used to have on disk. """
    print("\ntest_construction_matches_stored_scenes")
    for morph, physio in ((9, 9), (1, 1), (1, 9)):
        env = make_env(age_morph=morph, age_physio=physio)
        compare_to_scene(env.model, f"scene_act_{physio}_body_{morph}.xml",
                         f"constructed ({morph}, {physio})")
        env.close()
        del env
        gc.collect()


def test_set_embodiment_matches_stored_scenes():
    """ Every hot-swap lands on the same model the stored scene compiles to.

    The off-diagonal pairs are the ones worth having: they are the experiment, and a
    single-age implementation would pass the diagonal and fail here.
    """
    print("\ntest_set_embodiment_matches_stored_scenes")
    env = make_env()
    for morph, physio in ((1, 1), (9, 1), (1, 9), (3, 6), (6, 3), (9, 9)):
        env.set_embodiment(morph, physio)
        compare_to_scene(env.model, f"scene_act_{physio}_body_{morph}.xml",
                         f"set_embodiment({morph}, {physio})")
    env.close()


def test_fractional_ages():
    """ The point of the change: ages the pre-generated files could not express. """
    print("\ntest_fractional_ages")
    env = make_env()
    masses, gears = [], []
    for morph, physio in ((2.25, 7.75), (4.5, 4.5), (7.0, 2.0)):
        env.set_embodiment(morph, physio)
        env.reset(seed=0)
        env.step(env.action_space.sample())
        masses.append(float(env.model.body_mass.sum()))
        gears.append(float(env.model.actuator_gear[:, 0].mean()))
        check(f"({morph}, {physio}) compiles, resets and steps", True,
              f"mass {masses[-1]:.4f} kg, mean gear {gears[-1]:.4f}")

    check("mass follows the morphological age alone",
          masses == sorted(masses), " < ".join(f"{m:.3f}" for m in masses))
    check("gear follows the physiological age alone",
          gears == sorted(gears, reverse=True), " > ".join(f"{g:.3f}" for g in gears))

    for bad in (-0.5, 24.5):
        try:
            env.set_embodiment(bad, 9)
            check(f"age {bad} raises", False, "it did not")
        except ValueError:
            check(f"age {bad} raises", True)
    env.close()


def test_missing_limb_cut():
    """ A cut limb is gone before compilation, and stays gone across a swap.

    The amputated reference scenes are gitignored (a783ce6), so on a fresh clone they do not
    exist. The structural half of this section runs regardless; only the comparisons against
    those files are skipped, with the command that would produce them.
    """
    print("\ntest_missing_limb_cut")
    references = {(9, 9): "scene_act_9_body_9_left_arm.xml",
                  (1, 3): "scene_act_3_body_1_left_arm.xml"}
    absent = [name for name in references.values()
              if not os.path.exists(os.path.join(PRONE, name))]
    if absent:
        print(f"  [SKIP] {len(absent)} amputated reference scene(s) absent (gitignored). "
              "Generate with\n"
              "         python mimoEnv/assets/roll_over/generate_amputated_scenes.py")

    env = make_env(missing_limb='left_arm', missing_limb_mode='cut')
    if not absent:
        compare_to_scene(env.model, references[(9, 9)], "cut left_arm at (9, 9)")
    check("action space shrank", env.action_space.shape == (38,), str(env.action_space.shape))

    env.set_embodiment(1, 3)
    if not absent:
        compare_to_scene(env.model, references[(1, 3)], "cut left_arm, swapped to (1, 3)")
    check("the swap kept the limb missing", env.action_space.shape == (38,),
          "an embodiment swap must not silently restore an amputated limb")

    env.reset(seed=0)
    env.step(env.action_space.sample())
    check("cut env steps after the swap", True)
    env.close()


def test_missing_limb_ghost():
    """ Ghost keeps the intact body and the intact spaces, and only patches what it says. """
    print("\ntest_missing_limb_ghost")
    env = make_env(missing_limb='left_arm', missing_limb_mode='ghost')
    intact = mujoco.MjModel.from_xml_path(os.path.join(PRONE, "scene_act_9_body_9.xml"))

    live = (env.model.nq, env.model.nu, env.model.nsensor)
    check("spaces are unchanged -- this is what makes transfer possible",
          live == (intact.nq, intact.nu, intact.nsensor), str(live))
    check("geometry is the intact body",
          np.array_equal(env.model.geom_size, intact.geom_size)
          and np.array_equal(env.model.geom_pos, intact.geom_pos))

    ghost = np.asarray(env._ghost_actuators)
    others = np.setdiff1d(np.arange(env.model.nu), ghost)
    check("gear is zeroed on the ghost actuators and untouched elsewhere",
          np.all(env.model.actuator_gear[ghost, 0] == 0.0)
          and np.array_equal(env.model.actuator_gear[others], intact.actuator_gear[others]),
          f"{len(ghost)} zeroed, {len(others)} untouched")
    check("the ghost limb is massless",
          np.all(env.model.body_mass[env._ghost_bodies] < 1e-5),
          f"{len(env._ghost_bodies)} bodies")
    env.close()


def test_age_curriculum_ladder():
    """ The default ladder is unchanged, and a fine one divides the budget rather than growing it.

    No environment is built here -- it is pure schedule arithmetic -- so this section is cheap.
    """
    print("\ntest_age_curriculum_ladder")
    from mimoEnv.envs.morphological_curriculum import (AGES, age_ladder,
                                                       make_curriculum_callback)

    check("the default ladder is the historical one", age_ladder() == list(AGES), str(AGES))

    fine = age_ladder(30)
    check("30 stages span the same interval",
          len(fine) == 30 and fine[0] == float(AGES[0]) and fine[-1] == float(AGES[-1]),
          f"step {fine[1] - fine[0]:.4f} months")
    check("the ladder is strictly increasing", all(a < b for a, b in zip(fine, fine[1:])))

    try:
        age_ladder(1)
        check("a one-stage ladder raises", False, "it did not")
    except ValueError:
        check("a one-stage ladder raises", True)

    common = dict()
    default = make_curriculum_callback(argparse.Namespace(mgc='growth', mgc_stages=None, **common))
    check("the default curriculum is exactly the old behaviour",
          default.ages == list(AGES) and default.phase_steps == 250_000,
          f"{default.ages}, {default.phase_steps:,} steps per stage")

    staged = make_curriculum_callback(argparse.Namespace(mgc='growth', mgc_stages=30, **common))
    check("30 stages divide the same budget rather than multiplying it",
          len(staged.ages) == 30 and staged.phase_steps == 1_000_000 // 30,
          f"{staged.phase_steps:,} steps per stage")

    inverse = make_curriculum_callback(argparse.Namespace(mgc='inverse', mgc_stages=30, **common))
    check("the inverse curriculum walks the same ladder backwards",
          inverse._get_age_for_step(0) == staged._get_age_for_step(10 ** 9),
          f"{inverse._get_age_for_step(0):g} vs {staged._get_age_for_step(10 ** 9):g}")

    # 30.10.2026 '--mgc=stochastic' draws one age per rung of the same ladder from '--mgc_seed'
    # ('--mgc_stochastic_interval' is gone).
    def stochastic(seed):
        return make_curriculum_callback(argparse.Namespace(mgc='stochastic', mgc_stages=30,
                                                           mgc_seed=seed, **common))
    shuffled = stochastic(0)
    check("the stochastic curriculum keeps the growth ladder's rungs",
          shuffled.rung_starts == staged.rung_starts and shuffled.phase_steps == staged.phase_steps,
          f"{len(shuffled.sequence)} rungs of {shuffled.phase_steps:,} steps")
    check("... and draws every age from that ladder",
          set(shuffled.sequence) <= set(staged.ages) and len(set(shuffled.sequence)) > 1,
          f"{len(set(shuffled.sequence))} distinct of {len(staged.ages)}")
    check("... the same per seed and different across seeds",
          stochastic(0).sequence == shuffled.sequence and stochastic(1).sequence != shuffled.sequence)
    check("... and it is planned, so mgc.yml records it", shuffled.planned() is not None)

    # 20.10.2026 '--mgc_start_day' / '--mgc_end_day'.
    from mimoEnv.envs.morphological_curriculum import DAYS_PER_MONTH
    explicit = make_curriculum_callback(argparse.Namespace(
        mgc='growth', mgc_stages=30, mgc_start_day=30, mgc_end_day=270, **common))
    check("days 30-270 are the default range exactly", explicit.ages == staged.ages)
    lampl = make_curriculum_callback(argparse.Namespace(
        mgc='growth', mgc_stages=14, mgc_start_day=90, mgc_end_day=218, mgc_interval_cv=0.55,
        mgc_jump_cv=0.32, mgc_seed=3, **common))
    days = [age * DAYS_PER_MONTH for age in lampl.ages]
    check("a day range sets the first and last rung, also when varied",
          abs(days[0] - 90) < 1e-9 and abs(days[-1] - 218) < 1e-9 and len(days) == 14,
          f"day {days[0]:g} -> {days[-1]:g}, {len(days)} rungs")
    for bad, why in ((dict(mgc_stages=None, mgc_start_day=90), "without --mgc_stages"),
                     (dict(mgc_stages=14, mgc_start_day=218, mgc_end_day=90), "backwards"),
                     (dict(mgc_stages=14, mgc_end_day=800), "beyond 24 months")):
        try:
            make_curriculum_callback(argparse.Namespace(mgc='growth', **bad, **common))
            check(f"a day range {why} raises", False, "it did not")
        except ValueError:
            check(f"a day range {why} raises", True)


def test_age_curriculum_variance():
    """ '--mgc_interval_cv' / '--mgc_jump_cv' vary the ladder without breaking what it promises.

    At both CVs zero the schedule must be the periodic one bit for bit, whatever the budget. With
    either on it must still start at step 0 and the first age, end at the last age, stay strictly
    monotone, come back identical from its seed, and keep the two knobs independent of each
    other. And 'mgc.yml' must hold exactly what the callback did. No environment is built.
    """
    print("\ntest_age_curriculum_variance")
    import os
    import tempfile

    import yaml

    from mimoEnv.envs.morphological_curriculum import (AGES, RECORD_FILE, age_ladder,
                                                       growth_schedule, make_curriculum_callback)

    exact = True
    for stages in (None, 5, 20, 30):
        for total in (300_000, 1_000_000, 2_000_000):
            n = len(age_ladder(stages))
            phase = max(1, total // n)
            starts, ages = growth_schedule(stages, total)
            exact &= starts == [i * phase for i in range(n)] and ages == age_ladder(stages)
    check("both CVs at 0 reproduce the periodic ladder exactly", exact, "4 ladders x 3 budgets")

    starts, ages = growth_schedule(20, 1_000_000, interval_cv=0.55, jump_cv=0.32, seed=3)
    check("a varied ladder starts at step 0 and the first age and ends at the last age",
          starts[0] == 0 and ages[0] == float(AGES[0]) and ages[-1] == float(AGES[-1]),
          f"{ages[0]:g} -> {ages[-1]:g}")
    check("... stays strictly monotone in steps and in age",
          all(a < b for a, b in zip(starts, starts[1:])) and all(a < b for a, b in zip(ages, ages[1:])))
    durations = np.diff(starts + [1_000_000])
    check("... and is actually varied", np.ptp(durations) > 0 and np.ptp(np.diff(ages)) > 1e-6,
          f"rungs {durations.min():,}..{durations.max():,} steps, "
          f"jumps {np.diff(ages).min():.3f}..{np.diff(ages).max():.3f} months")
    check("the same seed draws the same ladder",
          growth_schedule(20, 1_000_000, 0.55, 0.32, 3) == (starts, ages))
    check("another seed draws another ladder",
          growth_schedule(20, 1_000_000, 0.55, 0.32, 4) != (starts, ages))
    check("the jumps do not depend on the interval CV",
          growth_schedule(20, 1_000_000, 0.0, 0.32, 3)[1] == ages)
    check("the intervals do not depend on the jump CV",
          growth_schedule(20, 1_000_000, 0.55, 0.0, 3)[0] == starts)

    many_starts, many_ages = growth_schedule(2000, 2_000_000, interval_cv=0.55, jump_cv=0.32, seed=0)
    d = np.diff(many_starts + [2_000_000])
    j = np.diff(many_ages)
    cv_d, cv_j = d.std() / d.mean(), j.std() / j.mean()
    check("the realised CVs are the requested ones", abs(cv_d - 0.55) < 0.03 and abs(cv_j - 0.32) < 0.03,
          f"interval {cv_d:.3f} (0.55), jump {cv_j:.3f} (0.32), 2000 rungs")

    try:
        growth_schedule(20, 1_000_000, interval_cv=-0.1)
        check("a negative CV raises", False, "it did not")
    except ValueError:
        check("a negative CV raises", True)
    for mode in ("stochastic", "none"):
        try:
            make_curriculum_callback(argparse.Namespace(mgc=mode, mgc_stages=None,
                                                        mgc_jump_cv=0.3))
            check(f"a CV with --mgc={mode} raises instead of doing nothing", False, "it did not")
        except ValueError:
            check(f"a CV with --mgc={mode} raises instead of doing nothing", True)

    flags = dict(mgc_stages=20, train_for=1_000_000,
                 mgc_interval_cv=0.55, mgc_jump_cv=0.32, mgc_seed=3)
    with tempfile.TemporaryDirectory() as tmp:
        cb = make_curriculum_callback(argparse.Namespace(mgc="growth", **flags), save_dir=tmp)
        check("the callback walks the ladder growth_schedule draws",
              cb.rung_starts == starts and cb.ages == ages)
        inverse = make_curriculum_callback(argparse.Namespace(mgc="inverse", **flags))
        check("the inverse curriculum walks the same varied ladder backwards",
              [inverse._get_age_for_step(s) for s in starts] == ages[::-1])

        # What '_on_step' does, at an episode boundary every 500 steps.
        for boundary in range(0, 1_000_000, 500):
            cb.num_timesteps = boundary
            age = cb._get_age_for_step(boundary)
            if age != cb.current_age:
                cb.current_age = age
                cb._note_swap(age)
        with open(os.path.join(tmp, RECORD_FILE)) as infile:
            record = yaml.safe_load(infile)
        check("mgc.yml holds the planned ladder",
              [r["step"] for r in record["planned"]] == starts
              and [r["age"] for r in record["planned"]] == ages)
        lags = [r["lag"] for r in record["realised"]]
        check("mgc.yml holds every realised swap, each at most one episode late",
              len(record["realised"]) == 20 and all(0 <= lag < 500 for lag in lags),
              f"{len(record['realised'])} swaps, max lag {max(lags)} steps")
        check("mgc.yml carries the flags that drew it, and no temp file is left behind",
              (record["mgc_interval_cv"], record["mgc_jump_cv"], record["mgc_seed"]) == (0.55, 0.32, 3)
              and record["skipped_rungs"] == [] and os.listdir(tmp) == [RECORD_FILE])

    with tempfile.TemporaryDirectory() as tmp:
        cb = make_curriculum_callback(argparse.Namespace(mgc="growth", **flags), save_dir=tmp)
        for s in (starts[0], starts[2]):
            cb.num_timesteps = s
            cb._note_swap(cb._get_age_for_step(s))
        with open(os.path.join(tmp, RECORD_FILE)) as infile:
            record = yaml.safe_load(infile)
        check("a rung passed without a swap is listed as skipped", record["skipped_rungs"] == [1],
              str(record["skipped_rungs"]))


def test_age_curriculum_target():
    """ '--mgc_target' moves only the age it names and keeps the other at its flag.

    05.12.2026 The curriculum used to move both ages together. With ``morph`` only the body grows
    and the strength stays at '--physio_age'; with ``physio`` the reverse. ``both`` must be the
    old behaviour exactly. The callback drives a recording stand-in for the VecEnv, so no
    environment is built -- 'set_embodiment' itself is covered by the sections above.
    """
    print("\ntest_age_curriculum_target")
    import tempfile

    import yaml

    from mimoEnv.envs.morphological_curriculum import RECORD_FILE, make_curriculum_callback

    class RecordingEnv:
        def __init__(self):
            self.calls = []

        def env_method(self, name, *args):
            self.calls.append((name,) + tuple(args))

    class RecordingLogger:
        def __init__(self):
            self.values = {}

        def record(self, key, value):
            self.values.setdefault(key, []).append(value)

    def drive(save_dir=None, **flags):
        """ Every swap the callback fires over a 1M-step run, at episode boundaries of 500. """
        flags.setdefault("mgc_stages", None)
        cb = make_curriculum_callback(argparse.Namespace(train_for=1_000_000, **flags),
                                      save_dir=save_dir)
        cb.verbose = 0
        env, logger = RecordingEnv(), RecordingLogger()
        # 'training_env'/'logger' are read-only properties of BaseCallback, backed by the model.
        cb.model = argparse.Namespace(get_env=lambda: env, logger=logger)
        for step in range(0, 1_000_000, 500):
            cb.num_timesteps = step
            age = cb._get_age_for_step(step)
            if age != cb.current_age:
                cb._apply_embodiment(age)
        return env.calls, logger.values

    both, _ = drive(mgc="growth", morph_age=9, physio_age=9)
    check("the default target moves both ages together, as before",
          [c[1:] for c in both] == [(a, a) for a in (1.0, 3.0, 6.0, 9.0)], str(both))
    explicit, _ = drive(mgc="growth", mgc_target="both", morph_age=9, physio_age=9)
    check("... and '--mgc_target=both' is that default", explicit == both)

    physio, logged = drive(mgc="growth", mgc_target="physio", morph_age=9, physio_age=9)
    check("'physio' grows only the strength: 9-month body, strength 1 -> 9",
          [c[1:] for c in physio] == [(9.0, a) for a in (1.0, 3.0, 6.0, 9.0)], str(physio))
    check("... and logs a flat body age beside the growing strength",
          logged["curriculum/morph_age"] == [9.0] * 4
          and logged["curriculum/physio_age"] == [1.0, 3.0, 6.0, 9.0])

    morph, _ = drive(mgc="inverse", mgc_target="morph", morph_age=1, physio_age=6)
    check("'morph' shrinks only the body under --mgc=inverse, strength fixed at --physio_age",
          [c[1:] for c in morph] == [(a, 6.0) for a in (9.0, 6.0, 3.0, 1.0)], str(morph))

    stochastic, _ = drive(mgc="stochastic", mgc_target="physio", mgc_stages=10, mgc_seed=2,
                          morph_age=4.5, physio_age=9)
    check("'stochastic' with 'physio' draws only strengths, at the fixed body",
          all(c[1] == 4.5 for c in stochastic) and len({c[2] for c in stochastic}) > 1,
          f"{len(stochastic)} swaps")

    with tempfile.TemporaryDirectory() as tmp:
        drive(save_dir=tmp, mgc="growth", mgc_target="physio", morph_age=9, physio_age=9)
        with open(os.path.join(tmp, RECORD_FILE)) as infile:
            record = yaml.safe_load(infile)
        check("mgc.yml names the target and the fixed age, and both ages per swap",
              record["mgc_target"] == "physio" and record["fixed_morph_age"] == 9.0
              and record["fixed_physio_age"] is None
              and [(r["morph_age"], r["physio_age"]) for r in record["realised"]]
              == [(9.0, a) for a in (1.0, 3.0, 6.0, 9.0)])

    for bad, why in ((dict(mgc="none", mgc_target="physio"), "without a curriculum"),
                     (dict(mgc="growth", mgc_target="strength"), "that is unknown")):
        try:
            make_curriculum_callback(argparse.Namespace(mgc_stages=None, **bad))
            check(f"a target {why} raises", False, "it did not")
        except ValueError:
            check(f"a target {why} raises", True)


def test_strip_textures():
    """ Dropping the textures must change the memory and nothing else.

    This is the whole claim behind ``--keep_textures`` being off by default: 1.02 GB of the
    1.024 GB model is ``tex_data`` -- seven emotion faces at 2500x15000 the roll-over experiment
    never displays -- and removing it leaves the compiled physics bit-identical. If that ever
    stops being true, every training run since 08.09.2026 is on a different body than it claims.

    Compared on an *amputated, off-diagonal, fractional* embodiment rather than the default, so
    the strip is exercised together with everything else that edits the spec.
    """
    print("\ntest_strip_textures")
    kwargs = dict(age_morph=4.5, age_physio=2.5, missing_limb='left_arm',
                  missing_limb_mode='cut')

    full = make_env(strip_textures=False, **kwargs)
    full_arrays = snapshot(full.model)
    full_arrays["_user"] = np.array(full.model.actuator_user, copy=True)
    full_sizes = (full.model.nq, full.model.nu, full.model.ngeom, full.model.nsensor,
                  full.model.nbody, full.model.njnt, full.model.nsite)
    full_tex = full.model.ntexdata
    full.close()
    del full
    gc.collect()

    lean = make_env(strip_textures=True, **kwargs)
    lean_arrays = snapshot(lean.model)
    lean_arrays["_user"] = np.array(lean.model.actuator_user, copy=True)
    lean_sizes = (lean.model.nq, lean.model.nu, lean.model.ngeom, lean.model.nsensor,
                  lean.model.nbody, lean.model.njnt, lean.model.nsite)

    worst, where = 0.0, "-"
    for field in FIELDS + ("_user",):
        a, b = full_arrays[field], lean_arrays[field]
        if a.shape != b.shape:
            worst, where = float("inf"), f"{field} shape"
            break
        difference = float(np.max(np.abs(a - b))) if a.size else 0.0
        if difference > worst:
            worst, where = difference, field

    check("physics is bit-identical with and without textures", worst == 0.0,
          f"worst {worst:.3e} in {where} over {len(FIELDS) + 1} fields")
    check("the model sizes are unchanged", full_sizes == lean_sizes,
          f"nq/nu/ngeom/nsensor/nbody/njnt/nsite {lean_sizes}")
    # Not zero: the textures still exist, they are 1x1. Thirteen of them -- eleven cube maps at
    # 6*1*1*3 bytes, one 2D at 3, one more cube -- come to exactly 219 bytes, against 1.02 GB.
    # Asserted as a bound rather than an equality so that adding a texture to the scene does not
    # fail this, while anything full-resolution surviving the strip does.
    check("the texture data is actually gone", lean.model.ntexdata < TEXTURE_BUDGET,
          f"{full_tex / 1e6:.1f} MB -> {lean.model.ntexdata} bytes")

    # The strip has to survive an embodiment swap, or a curriculum would quietly pay the 937 ms
    # again from the second stage onwards.
    lean.set_embodiment(7.0, 9.0)
    check("it survives an embodiment swap", lean.model.ntexdata < TEXTURE_BUDGET,
          f"{lean.model.ntexdata} bytes after set_embodiment")

    lean.reset(seed=0)
    lean.step(lean.action_space.sample())
    check("a textureless env resets and steps", True)
    lean.close()


def test_slope():
    """ ``--slope`` must tilt gravity about MIMo's long axis and change nothing else.

    04.10.2026 The incline is a patch on the compiled model like the floor properties, so the
    claims are the same kind: a level run is untouched, the patch is the only difference to it,
    and it is still there after ``set_embodiment`` has compiled a new model. The sign is checked
    against MIMo's own body, because "positive rises towards his left" is a statement about
    him and not about the world frame.
    """
    print("\ntest_slope")
    level = make_env(strip_textures=True)
    level_arrays = snapshot(level.model)
    level_gravity = np.array(level.model.opt.gravity, copy=True)
    level.close()
    del level
    gc.collect()
    g = float(np.linalg.norm(level_gravity))
    check("a level env keeps the compiled gravity", np.array_equal(level_gravity, [0.0, 0.0, -g]),
          f"{level_gravity}")

    def expected(degrees):
        angle = np.deg2rad(degrees)
        return g * np.array([0.0, -np.sin(angle), -np.cos(angle)])

    env = make_env(strip_textures=True, slope=5.0)
    check("gravity is rotated about the world x axis",
          np.allclose(env.model.opt.gravity, expected(5.0), atol=1e-12, rtol=0.0),
          f"{env.model.opt.gravity}")
    worst = max((float(np.max(np.abs(level_arrays[f] - np.asarray(getattr(env.model, f)))))
                 if level_arrays[f].size else 0.0) for f in FIELDS)
    check("nothing but gravity differs from the level model", worst == 0.0,
          f"worst {worst:.3e} over {len(FIELDS)} fields")

    env.reset(seed=0)
    left, right = env.data.body('left_hand').xpos[1], env.data.body('right_hand').xpos[1]
    check("world +y is MIMo's left, so a positive slope rises towards his left", left > right,
          f"left hand y {left:+.3f}, right hand y {right:+.3f}")

    env._apply_slope()
    check("a second pass over the same model is a no-op",
          np.allclose(env.model.opt.gravity, expected(5.0), atol=1e-12, rtol=0.0))

    # 45 degrees is past the friction cone of the default floor (mu = 1), so a limp MIMo has to
    # go downhill, which for a positive slope is towards -y. Also the swap check: the new angle
    # only reaches the model through 'initialize' on the recompiled one.
    env.slope = 45.0
    env.set_embodiment(9.0, 9.0)
    check("the slope survives an embodiment swap",
          np.allclose(env.model.opt.gravity, expected(45.0), atol=1e-12, rtol=0.0),
          f"{env.model.opt.gravity}")
    env.reset(seed=0)
    start_y = float(env.data.body('hip').xpos[1])
    for _ in range(100):
        env.step(env.actuation_model.neutral_action())
    drift = float(env.data.body('hip').xpos[1]) - start_y
    check("a limp MIMo goes downhill, towards -y on a positive slope", drift < -0.1,
          f"hip moved {drift:+.3f} m in 100 steps at +45 deg")
    env.close()

    for bad in (90.5, -91.0):
        try:
            make_env(strip_textures=True, slope=bad)
            raised = False
        except ValueError:
            raised = True
        check(f"slope={bad} raises", raised)


def test_siegel_device():
    """ ``--seatback_angle``/``--base_angle`` must add the device and leave MIMo himself alone.

    06.10.2026 The claims: no device unless asked; with it, MIMo's own body is the one the level
    env compiles; he starts in contact with the device, at rest and at rho = 0; and rho is a roll
    about his own long axis, so that a complete roll reads 1 at any incline -- against the
    world's vertical it would read 0.93 at 40/30 and never count as a success.
    """
    print("\ntest_siegel_device")
    import mujoco
    from mimoEnv import siegel_device

    level = make_env(strip_textures=True)
    level_arrays = snapshot(level.model)
    level_ngeom = level.model.ngeom
    check("no device unless asked for", not siegel_device.device_geom_ids(level.model))
    level.close()
    del level
    gc.collect()

    env = make_env(strip_textures=True, seatback_angle=28.0, base_angle=15.0)
    device_ids = siegel_device.device_geom_ids(env.model)
    check("the device adds two panels and six rims", len(device_ids) == 8,
          f"{len(device_ids)} colliding geoms, {env.model.ngeom - level_ngeom} in total")
    mimo = [i for i in range(env.model.ngeom) if env.model.geom_bodyid[i] != 0
            and env.model.body(env.model.geom_bodyid[i]).name not in
            ('siegel_device', 'siegel_seatback', 'siegel_base')]
    # The device's three bodies are appended after MIMo's, hence the slice on 'body_mass'.
    worst = max(float(np.max(np.abs(
                    level_arrays[f] - np.asarray(getattr(env.model, f))[:len(level_arrays[f])])))
                for f in ("body_mass", "jnt_range", "actuator_gear", "dof_damping",
                          "jnt_stiffness"))
    check("MIMo's own body is unchanged", worst == 0.0 and len(mimo) == level_ngeom - 1,
          f"worst {worst:.3e}, {len(mimo)} MIMo geoms")

    for seatback, base in ((0.0, 0.0), (28.0, 15.0), (40.0, 30.0)):
        env.seatback_angle, env.base_angle = seatback, base
        env.set_embodiment(9.0, 9.0)
        env.reset(seed=0)
        label = f"{seatback:g}/{base:g}"
        touching = any((c.geom1 in device_ids) != (c.geom2 in device_ids)
                       for c in env.data.contact[:env.data.ncon])
        rho = float(env.get_achieved_goal_cos_mean()[0])
        speed = float(np.linalg.norm(env.data.qvel[:3]))
        check(f"{label}: MIMo starts on the device, at rho 0 and nearly at rest",
              touching and rho < 0.01 and speed < 0.1,
              f"rho {rho:.4f}, root speed {speed:.3f} m/s")
        for _ in range(100):
            _, _, _, _, info = env.step(env.actuation_model.neutral_action())
        check(f"{label}: a limp MIMo stays supine", float(info['episode_rho_max']) < 0.02,
              f"rho_max {float(info['episode_rho_max']):.4f} over 100 steps")

        # The ideal roll: 180 deg about the root's own long axis (local z), kinematics only.
        env.reset(seed=0)
        turn, turned = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), np.pi)
        mujoco.mju_mulQuat(turned, env.data.qpos[3:7].copy(), turn)
        env.data.qpos[3:7] = turned
        mujoco.mj_forward(env.model, env.data)
        rho = float(env.get_achieved_goal_cos_mean()[0])
        world = float(np.mean([(1.0 - env.data.body(b).xmat.reshape(3, 3)[2, 0]) / 2.0
                               for b in ('hip', 'chest')]))
        check(f"{label}: a complete roll reads rho 1", rho > 0.99,
              f"rho {rho:.3f}; against the world's vertical it would be {world:.3f}")
    env.close()

    for bad in (dict(starting_position='prone'), dict(isr=True), dict(goal_function='gravity')):
        try:
            make_env(strip_textures=True, seatback_angle=10.0, **bad)
            raised = False
        except ValueError:
            raised = True
        check(f"the device with {bad} raises", raised)


def test_writes_no_files():
    """ The cluster regression, at the level the cluster actually runs.

    Building an env and swapping its embodiment must leave the asset tree untouched, because on
    the cluster it is one shared home and may be read-only. This is the failure the whole change
    exists to remove: the old growth wrote a fixed '<scene>_temp.xml' next to the original.
    """
    print("\ntest_writes_no_files")
    watched = os.path.join(SCENE_DIRECTORY)

    def fingerprint():
        entries = {}
        for root, _, files in os.walk(watched):
            for name in files:
                path = os.path.join(root, name)
                try:
                    stat = os.stat(path)
                except OSError:
                    continue
                entries[path] = (stat.st_mtime_ns, stat.st_size)
        return entries

    before = fingerprint()
    env = make_env(age_morph=4.5, age_physio=2.5, missing_limb='left_side',
                   missing_limb_mode='cut')
    env.set_embodiment(7.25, 3.75)
    env.reset(seed=0)
    env.step(env.action_space.sample())
    env.close()
    del env
    gc.collect()
    after = fingerprint()

    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    changed = sorted(p for p in set(before) & set(after) if before[p] != after[p])
    check("no file created", not added, ", ".join(os.path.basename(p) for p in added[:5]))
    check("no file deleted", not removed, ", ".join(os.path.basename(p) for p in removed[:5]))
    check("no file modified", not changed, ", ".join(os.path.basename(p) for p in changed[:5]))


def test_headless_cut():
    """ The head is cut, the vestibular sense survives it, and both survive an embodiment swap.

    26.12.2026 The head is the one cut whose subtree carries a sense MIMo keeps: the
    'vestibular' site sits on 'head', and 'mimoGrowth.spec.remove_bodies' re-homes it onto
    'upper_body' before deleting the head (see 'KEEP_SITES'). 'spec_check.py
    test_missing_head_vestibular' proves the re-homed site measures what the head-borne one did.
    This section proves the *environment* carries that model: there are no stored head scenes,
    so the reference is the spec route itself, 'grow_spec(..., remove=("head",))'.

    Textures are stripped on both sides (physics-neutral, 'test_strip_textures'), which keeps
    the section at one ~1.8 GB env at a time.
    """
    print("\ntest_headless_cut")
    from mimoEnv.envs.roll_over import BASE_SCENE
    from mimoGrowth.spec import grow_spec, strip_textures

    def grown_reference(morph, physio):
        spec = grow_spec(BASE_SCENE, morph, physio, remove=("head",))
        strip_textures(spec)
        return spec.compile()

    def check_headless(env, morph, physio):
        label = f"({morph}, {physio})"
        model = env.model

        # Test 1: the head and everything on it is gone. 46 actuators intact, minus the three
        # neck actuators and three per eye.
        for body in ("head", "left_eye", "right_eye"):
            check(f"{label} no body {body!r}",
                  mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body) == -1)
        check(f"{label} action space shrank by the head's nine actuators",
              env.action_space.shape == (37,), str(env.action_space.shape))

        # Test 3: the live model is the one the spec route compiles to, every compared field,
        # every site -- the re-homed 'vestibular' among them -- and the same sizes.
        reference = grown_reference(morph, physio)
        worst, where = 0.0, "-"
        for field in FIELDS + ("site_pos", "site_quat", "site_bodyid"):
            a, b = getattr(reference, field), getattr(model, field)
            if a.shape != b.shape:
                worst, where = float("inf"), f"{field} shape {a.shape} vs {b.shape}"
                break
            difference = float(np.max(np.abs(a - b))) if a.size else 0.0
            if difference > worst:
                worst, where = difference, field
        sizes = (reference.nq, reference.nu, reference.nsensor)
        live = (model.nq, model.nu, model.nsensor)
        check(f"{label} env model is the grow_spec(remove=head) model",
              worst == 0.0 and sizes == live,
              f"worst {worst:.3e} ({where}), nq/nu/nsensor {live}"
              + ("" if sizes == live else f" != {sizes}"))
        site = model.site("vestibular")
        check(f"{label} vestibular site sits on upper_body",
              model.body(model.site_bodyid[site.id]).name == "upper_body")
        site_pos = model.site_pos[site.id].copy()
        del reference
        gc.collect()

        # Test 2: the observation is the two sensors, in this order. Directly after 'step' the
        # observation and 'env.data' describe the same state (no 'mj_forward' in between,
        # 'sensory_delay' 0). The steps are only there so the gyro is not ~0.
        env.action_space.seed(0)
        env.reset(seed=0)
        for _ in range(20):
            obs, *_ = env.step(env.action_space.sample())
        sensors = np.concatenate([env.data.sensor("vestibular_acc").data,
                                  env.data.sensor("vestibular_gyro").data])
        vestibular = np.asarray(obs["vestibular"], dtype=np.float64)
        check(f"{label} vestibular observation has shape (6,)", vestibular.shape == (6,),
              str(vestibular.shape))
        if vestibular.shape == (6,):
            check(f"{label} vestibular observation is the acc and gyro sensors",
                  np.array_equal(vestibular, sensors),
                  f"max |obs - sensors| {np.max(np.abs(vestibular - sensors)):.3e}")
        check(f"{label} MIMo is moving, so the comparison above means something",
              np.linalg.norm(sensors[3:]) > 1e-3, f"|gyro| {np.linalg.norm(sensors[3:]):.3e}")
        return site_pos

    env = make_env(missing_limb="head", missing_limb_mode="cut", strip_textures=True)
    site_9 = check_headless(env, 9, 9)

    # Test 4: a swap rebuilds the model; the head must stay gone and the site must move with
    # the new body. Local coordinates in 'upper_body', so the trunk length, not the posture.
    env.set_embodiment(1, 3)
    site_1 = check_headless(env, 1, 3)
    check("the swap re-grew the re-homed site with the body",
          not np.allclose(site_9, site_1), f"{site_9} -> {site_1}")
    env.close()
    del env
    gc.collect()

    # Test 5: the 'gravity' goal seeds its estimate from the accelerometer at reset, and a
    # headless MIMo is not at rest there -- measured 20.12.2026, 2/40 supine resets at 1 month
    # read prone. So the combination must raise, however the head is spelled.
    for limb in ("head", "left_arm+head"):
        try:
            env = make_env(missing_limb=limb, missing_limb_mode="cut", goal_function="gravity",
                           strip_textures=True)
            env.close()
            check(f"missing_limb={limb!r} with the gravity goal raises", False, "it did not")
        except ValueError:
            check(f"missing_limb={limb!r} with the gravity goal raises", True)
        gc.collect()

    # ...and only that combination: a cut arm seeds correctly (0/40 bad resets at every age).
    try:
        env = make_env(missing_limb="left_arm", missing_limb_mode="cut", goal_function="gravity",
                       strip_textures=True)
        env.close()
        check("missing_limb='left_arm' with the gravity goal still builds", True)
    except ValueError as error:
        check("missing_limb='left_arm' with the gravity goal still builds", False, str(error))
    gc.collect()


SECTIONS = [
    'test_construction_matches_stored_scenes', 'test_set_embodiment_matches_stored_scenes',
    'test_fractional_ages', 'test_missing_limb_cut', 'test_missing_limb_ghost',
    'test_age_curriculum_ladder', 'test_age_curriculum_variance', 'test_age_curriculum_target',
    'test_strip_textures',
    'test_slope', 'test_siegel_device', 'test_writes_no_files', 'test_headless_cut',
]


if __name__ == '__main__':
    import sys

    argv = sys.argv[1:]
    if argv == ['--list']:
        print("\n".join(SECTIONS))
        raise SystemExit(0)

    names = argv or SECTIONS
    unknown = [name for name in names if name not in SECTIONS]
    if unknown:
        raise SystemExit(f"Unknown section(s) {unknown}. Use --list to see the names.")

    print(f"Embodiment acceptance checks for MIMoRollOver-v0 -- {', '.join(names)}")
    for name in names:
        globals()[name]()

    print()
    if FAILURES:
        print(f"FAILED ({len(FAILURES)}): " + ", ".join(FAILURES))
        raise SystemExit(1)
    print(f"All checks passed ({len(names)} section(s)).")
